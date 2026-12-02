// The stateful mapper: filters, rate limits, hidden and virtual outputs, and calibration.

#include "remap/remap.h"
#include "remap/remap_internal.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <unordered_map>

namespace babble::remap {

struct Engine::State {
    bool has_last = false;          // last_final and last_smoothed are valid.
    uint64_t last_src_t = 0;        // The t_ns of the last source sample that advanced the filters.
    uint64_t last_now = 0;
    float last_smoothed = 0, last_final = 0;

    Smoothing mode = Smoothing::None;
    bool ema_init = false;
    float ema = 0;
    OneEuroParams euro_params{};
    OneEuro euro{1};

    bool auto_init = false;         // auto_calibrate's range.
    float auto_min = 0, auto_max = 0;
};

namespace {

using Lookup = std::unordered_map<std::string, size_t>;

// Reads the (combined) source of p from the snapshot, or returns false if the source is missing.
bool read_source(const ParamMap &p, const ExpressionState::Snapshot &raw, const Lookup &index, Signal &out) {
    const auto a = index.find(p.source.empty() ? p.target : p.source);
    if (a == index.end())
        return false;
    out = raw.signals[a->second];
    if (p.combine == Combine::None || p.source_b.empty())
        return true;
    const auto b = index.find(p.source_b);
    if (b == index.end())
        return true;
    const Signal &sb = raw.signals[b->second];
    out.value = combine(p.combine, out.value, sb.value, p.combine_weight);
    out.confidence = std::min(out.confidence, sb.confidence);
    out.t_ns = std::max(out.t_ns, sb.t_ns);
    return true;
}

float output_span(const ParamMap &p) { return std::fabs(p.out_max - p.out_min); }

}

void Engine::set_profile(Profile p) {
    // Keep one ParamMap per target (the last one wins) and drop the internal ones.
    std::vector<ParamMap> params;
    for (auto &m : p.params) {
        if (m.target.empty() || detail::is_internal(m.target))
            continue;
        auto it = std::find_if(params.begin(), params.end(), [&](const ParamMap &x) { return x.target == m.target; });
        if (it != params.end())
            *it = std::move(m);
        else
            params.push_back(std::move(m));
    }
    p.params = std::move(params);
    // The filter state of targets that are still mapped stays, so a slider change does not jump.
    for (auto it = state_.begin(); it != state_.end();) {
        const bool kept =
            std::any_of(p.params.begin(), p.params.end(), [&](const ParamMap &m) { return m.target == it->first; });
        it = kept ? std::next(it) : state_.erase(it);
    }
    profile_ = std::move(p);
}

void Engine::reset_filters() { state_.clear(); }

void Engine::process(const ExpressionState::Snapshot &raw, uint64_t now_ns, std::vector<Output> &out) {
    out.clear();
    const size_t n = std::min(raw.names.size(), raw.signals.size());
    Lookup index;
    index.reserve(n);
    for (size_t i = 0; i < n; i++)
        index.emplace(raw.names[i], i);

    // Calibration records the source of each target before any mapping.
    if (calibrating_) {
        for (auto &[target, c] : calib_) {
            const auto it = std::find_if(profile_.params.begin(), profile_.params.end(),
                                         [&](const ParamMap &m) { return m.target == target; });
            Signal s;
            if (!read_source(it != profile_.params.end() ? *it : default_for(target), raw, index, s))
                continue;
            if (c.samples == 0) {
                c.min = c.max = s.value;
            } else {
                c.min = std::min(c.min, s.value);
                c.max = std::max(c.max, s.value);
            }
            c.samples++;
        }
    }

    if (profile_.bypass) {
        for (size_t i = 0; i < n; i++)
            out.push_back(Output{raw.names[i], raw.signals[i], raw.signals[i], Trace{}, false});
        for (auto &o : out)
            o.trace.source = o.trace.normalized = o.trace.deadzoned = o.trace.curved = o.trace.gained =
                o.trace.output = o.trace.smoothed = o.trace.final = o.raw.value;
        return;
    }

    std::unordered_map<std::string, const ParamMap *> maps;
    for (const auto &m : profile_.params)
        maps.emplace(m.target, &m);
    const std::set<std::string> hidden(profile_.hidden.begin(), profile_.hidden.end());

    const auto map_one = [&](const ParamMap &p, const Signal &src) {
        Output o;
        o.name = p.target;
        o.raw = src;
        o.has_map = true;
        auto &sp = state_[p.target];
        if (!sp)
            sp = std::make_shared<State>();
        State &st = *sp;

        if (p.mute || !p.enabled) {
            const float v = shape(p, src.value, &o.trace);
            st = State{};
            o.mapped = Signal{v, src.confidence, src.t_ns};
            return o;
        }

        const bool fresh = !st.has_last || src.t_ns == 0 || src.t_ns != st.last_src_t;
        const bool gated = st.has_last && src.confidence < p.min_confidence;
        const bool advance = fresh && !gated;

        // auto_calibrate replaces the input range with the range seen so far once it is wide enough.
        const ParamMap *pp = &p;
        ParamMap calibrated;
        if (p.auto_calibrate) {
            if (advance) {
                if (!st.auto_init) {
                    st.auto_min = st.auto_max = src.value;
                    st.auto_init = true;
                } else {
                    st.auto_min = std::min(st.auto_min, src.value);
                    st.auto_max = std::max(st.auto_max, src.value);
                }
            }
            if (st.auto_init && st.auto_max - st.auto_min >= detail::kMinCalibrationSpan) {
                calibrated = p;
                const bool reversed = p.in_min > p.in_max;
                calibrated.in_min = reversed ? st.auto_max : st.auto_min;
                calibrated.in_max = reversed ? st.auto_min : st.auto_max;
                pp = &calibrated;
            }
        } else {
            st.auto_init = false;
        }

        float v = shape(*pp, src.value, &o.trace);
        if (!advance) {
            // A repeated or low-confidence sample holds the last output.
            o.trace.smoothed = st.last_smoothed;
            o.trace.final = st.last_final;
            o.mapped = Signal{st.last_final, src.confidence, src.t_ns};
            return o;
        }

        double dt = 0;
        if (st.has_last && src.t_ns && st.last_src_t && src.t_ns > st.last_src_t)
            dt = double(src.t_ns - st.last_src_t) * 1e-9;
        else if (st.has_last && now_ns > st.last_now)
            dt = double(now_ns - st.last_now) * 1e-9;

        // 8. smoothing
        if (p.smoothing != st.mode) {
            st.mode = p.smoothing;
            st.ema_init = false;
            st.euro = OneEuro(1, p.one_euro);
            st.euro_params = p.one_euro;
        }
        if (p.smoothing == Smoothing::Ema) {
            if (!st.ema_init) {
                st.ema = v;
                st.ema_init = true;
            } else {
                const float alpha = v >= st.ema || p.ema_alpha_fall <= 0 ? p.ema_alpha : p.ema_alpha_fall;
                st.ema += alpha * (v - st.ema);
            }
            v = st.ema;
        } else if (p.smoothing == Smoothing::OneEuro) {
            if (!(st.euro_params == p.one_euro)) {
                st.euro = OneEuro(1, p.one_euro);
                st.euro_params = p.one_euro;
            }
            v = float(st.euro.apply(double(v), dt));
        }
        if (p.hysteresis > 0 && st.has_last && std::fabs(v - st.last_smoothed) < p.hysteresis * output_span(p))
            v = st.last_smoothed;
        o.trace.smoothed = v;
        const float smoothed = v;

        // 9. rate limit
        if (st.has_last && dt > 0) {
            const float delta = v - st.last_final;
            const float fall = p.max_speed_fall > 0 ? p.max_speed_fall : p.max_speed;
            if (delta > 0 && p.max_speed > 0)
                v = st.last_final + std::min(delta, float(p.max_speed * dt));
            else if (delta < 0 && fall > 0)
                v = st.last_final + std::max(delta, float(-fall * dt));
        }
        if (p.snap > 0) {
            const float lo = std::min(p.out_min, p.out_max), hi = std::max(p.out_min, p.out_max);
            const float band = p.snap * (hi - lo);
            if (v - lo <= band)
                v = lo;
            else if (hi - v <= band)
                v = hi;
        }
        o.trace.final = v;

        st.has_last = true;
        st.last_src_t = src.t_ns;
        st.last_now = now_ns;
        st.last_smoothed = smoothed;
        st.last_final = v;
        o.mapped = Signal{v, src.confidence, src.t_ns};
        return o;
    };

    for (size_t i = 0; i < n; i++) {
        const std::string &name = raw.names[i];
        const Signal &s = raw.signals[i];
        if (detail::is_internal(name)) {
            Output o{name, s, s, Trace{}, false};
            o.trace.source = o.trace.final = s.value;
            out.push_back(std::move(o));
            continue;
        }
        if (hidden.count(name))
            continue;
        const auto m = maps.find(name);
        Signal src;
        if (m == maps.end() || !read_source(*m->second, raw, index, src)) {
            Output o{name, s, s, Trace{}, false};
            o.trace.source = o.trace.normalized = o.trace.deadzoned = o.trace.curved = o.trace.gained =
                o.trace.output = o.trace.smoothed = o.trace.final = s.value;
            out.push_back(std::move(o));
            continue;
        }
        out.push_back(map_one(*m->second, src));
    }
    // Virtual outputs: targets that are not raw signals.
    for (const auto &p : profile_.params) {
        if (index.count(p.target) || hidden.count(p.target))
            continue;
        Signal src;
        if (read_source(p, raw, index, src))
            out.push_back(map_one(p, src));
    }
}

void Engine::calibrate_begin(const std::vector<std::string> &targets) {
    calib_.clear();
    std::vector<std::string> list = targets;
    if (list.empty())
        for (const auto &m : profile_.params)
            list.push_back(m.target);
    for (const auto &t : list)
        if (!t.empty() && !detail::is_internal(t))
            calib_[t] = CalibrationResult{t, 0, 0, 0};
    calibrating_ = true;
}

std::vector<Engine::CalibrationResult> Engine::calibration() const {
    std::vector<CalibrationResult> out;
    for (const auto &[t, c] : calib_)
        out.push_back(c);
    return out;
}

std::vector<Engine::CalibrationResult> Engine::calibrate_end(bool apply) {
    auto results = calibration();
    calibrating_ = false;
    calib_.clear();
    if (!apply)
        return results;
    Profile p = profile_;
    for (const auto &c : results) {
        if (c.samples < 2 || c.max - c.min < detail::kMinCalibrationSpan)
            continue;
        auto it = std::find_if(p.params.begin(), p.params.end(), [&](const ParamMap &m) { return m.target == c.target; });
        if (it == p.params.end()) {
            p.params.push_back(default_for(c.target));
            it = std::prev(p.params.end());
        }
        // Keep the direction of a reversed range.
        const bool reversed = it->in_min > it->in_max;
        it->in_min = reversed ? c.max : c.min;
        it->in_max = reversed ? c.min : c.max;
    }
    set_profile(std::move(p));
    return results;
}

}
