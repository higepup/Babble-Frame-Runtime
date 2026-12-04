// The stateful mapper: a plan compiled from the profile, filters, rate limits, hidden and virtual outputs, and
// calibration.

#include "remap/remap.h"
#include "remap/remap_internal.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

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

// Everything an update needs, resolved to indices.
struct Engine::Plan {
    struct Step {
        Combine op;
        uint32_t idx;               // The raw index of the step's signal.
        float scale, weight;
    };
    struct Item {
        int raw = -1;               // The raw index of the output's own name, -1 for a virtual output.
        const ParamMap *map = nullptr;   // Null: pass the raw value through.
        uint32_t src = 0;           // The raw index of the source (maps only).
        uint32_t step_begin = 0, step_end = 0;
        State *st = nullptr;
        CalibAcc *calib = nullptr;
    };
    std::vector<std::string> names;  // The raw names this plan was made for.
    std::vector<Item> items;
    std::vector<std::string> out_names;
    std::vector<Step> steps;
    // The output index of each eye signal for the link stage, -1 if missing.
    enum EyeSlot { kLL, kRL, kLW, kRW, kLS, kRS, kLX, kLY, kRX, kRY, kEyeSlots };
    int eye[kEyeSlots];
    // The face correction: raw indices of its inputs (-1 = missing, read as 0) and outputs (-1 = skipped).
    bool correction = false;
    std::vector<int> corr_in, corr_out;
    // The eye calibration: raw indices per eye of X, Y, Lid, Widen, Squint (-1 = missing).
    bool eye_cal = false;
    int eye_raw[2][5];
    std::vector<Signal> scratch;   // The raw values with the corrected outputs.
};

// The time-based part of the eye link.
struct Engine::LinkState {
    uint64_t last_ns = 0;
    float lid_w = -1, widen_w = -1, squint_w = -1;   // The sync weights (-1 = not started).
    uint64_t lopsided_since = 0;
    bool verg_init = false;
    float verg = 0;
    bool off_init = false;
    float off_x = 0, off_y = 0;      // The usual left - right gaze, for an eye that is closed.
    bool y_init = false;
    float last_y = 0;
};

Engine::Engine() = default;
Engine::~Engine() = default;
Engine::Engine(Engine &&) noexcept = default;
Engine &Engine::operator=(Engine &&) noexcept = default;

namespace {

float output_span(const ParamMap &p) { return std::fabs(p.out_max - p.out_min); }

void fill_trace(Trace *t, float v) {
    if (t)
        t->source = t->normalized = t->deadzoned = t->curved = t->gained = t->output = t->smoothed = t->final = v;
}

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
    dirty_ = true;   // The plan points into profile_.params.
}

void Engine::reset_filters() {
    state_.clear();
    dirty_ = true;   // The plan points at the states.
}

bool Engine::compile(const std::vector<std::string> &raw_names) {
    if (plan_ && !dirty_ && plan_->names == raw_names)
        return false;
    auto plan = std::make_unique<Plan>();
    plan->names = raw_names;
    std::unordered_map<std::string_view, uint32_t> index;
    index.reserve(raw_names.size());
    for (uint32_t i = 0; i < raw_names.size(); i++)
        index.emplace(raw_names[i], i);
    const auto find = [&](const std::string &name) -> int {
        const auto it = index.find(name);
        return it == index.end() ? -1 : int(it->second);
    };
    std::unordered_map<std::string_view, const ParamMap *> maps;
    for (const auto &m : profile_.params)
        maps.emplace(m.target, &m);
    const std::unordered_set<std::string_view> hidden(profile_.hidden.begin(), profile_.hidden.end());
    const auto calib_of = [&](const std::string &name) -> CalibAcc * {
        if (!calibrating_)
            return nullptr;
        const auto it = calib_.find(name);
        return it == calib_.end() ? nullptr : &it->second;
    };

    // Resolves a map's source and steps; false if its source does not exist.
    const auto add_map = [&](Plan::Item &item, const ParamMap &p) {
        const int src = find(p.source.empty() ? p.target : p.source);
        if (src < 0)
            return false;
        item.map = &p;
        item.src = uint32_t(src);
        item.step_begin = uint32_t(plan->steps.size());
        for (const auto &s : p.combines) {
            const int idx = find(s.source);
            if (idx >= 0 && s.op != Combine::None)
                plan->steps.push_back({s.op, uint32_t(idx), s.scale, s.weight});
        }
        item.step_end = uint32_t(plan->steps.size());
        auto &sp = state_[p.target];
        if (!sp)
            sp = std::make_shared<State>();
        item.st = sp.get();
        return true;
    };

    for (uint32_t i = 0; i < raw_names.size(); i++) {
        const std::string &name = raw_names[i];
        Plan::Item item;
        item.raw = int(i);
        if (!profile_.bypass && !detail::is_internal(name)) {
            if (hidden.count(name))
                continue;
            if (const auto m = maps.find(name); m != maps.end())
                add_map(item, *m->second);
        }
        if (!detail::is_internal(name))
            item.calib = calib_of(name);
        plan->items.push_back(item);
        plan->out_names.push_back(name);
    }
    // Virtual outputs: targets that are not raw signals.
    if (!profile_.bypass)
        for (const auto &p : profile_.params) {
            if (index.count(p.target) || hidden.count(p.target))
                continue;
            Plan::Item item;
            if (!add_map(item, p))
                continue;
            item.calib = calib_of(p.target);
            plan->items.push_back(item);
            plan->out_names.push_back(p.target);
        }
    static const char *const kEyeNames[Plan::kEyeSlots] = {
        "LeftEyeLid",    "RightEyeLid", "LeftEyeWiden", "RightEyeWiden", "LeftEyeSquint",
        "RightEyeSquint", "LeftEyeX",   "LeftEyeY",     "RightEyeX",     "RightEyeY"};
    for (int s = 0; s < Plan::kEyeSlots; s++) {
        const auto it = std::find(plan->out_names.begin(), plan->out_names.end(), kEyeNames[s]);
        plan->eye[s] = it == plan->out_names.end() ? -1 : int(it - plan->out_names.begin());
    }
    const FaceCorrection &fc = profile_.correction;
    if (!profile_.bypass && fc.enabled && !fc.outputs.empty() &&
        fc.weights.size() == fc.outputs.size() * (fc.inputs.size() + 1)) {
        for (const auto &n : fc.inputs)
            plan->corr_in.push_back(find(n));
        for (const auto &n : fc.outputs)
            plan->corr_out.push_back(find(n));
        // Only worth running if at least one output and one input exist.
        plan->correction = std::any_of(plan->corr_out.begin(), plan->corr_out.end(), [](int i) { return i >= 0; }) &&
                           std::any_of(plan->corr_in.begin(), plan->corr_in.end(), [](int i) { return i >= 0; });
    }
    const EyeCalibration &ec = profile_.eye_calibration;
    if (!profile_.bypass && ec.enabled) {
        static const char *const kParts[5] = {"X", "Y", "Lid", "Widen", "Squint"};
        for (int e = 0; e < 2; e++)
            for (int k = 0; k < 5; k++) {
                plan->eye_raw[e][k] = find(std::string(e ? "Right" : "Left") + "Eye" + kParts[k]);
                plan->eye_cal = plan->eye_cal || plan->eye_raw[e][k] >= 0;
            }
    }
    plan_ = std::move(plan);
    dirty_ = false;
    return true;
}

bool Engine::needs_compile(size_t raw_count) const { return !plan_ || dirty_ || plan_->names.size() != raw_count; }

size_t Engine::output_count() const { return plan_ ? plan_->items.size() : 0; }

const std::string &Engine::output_name(size_t i) const { return plan_->out_names[i]; }

bool Engine::output_has_map(size_t i) const { return plan_->items[i].map != nullptr; }

namespace {

// Steps 8 and 9 and the confidence gate for one mapped value; the shape (steps 2 to 7) is done here as well.
template <class State>
Signal map_value(const ParamMap &p, State &st, const Signal &src, uint64_t now_ns, Trace *trace) {
    if (p.mute || !p.enabled) {
        const float v = shape(p, src.value, trace);
        st = State{};
        return Signal{v, src.confidence, src.t_ns};
    }

    const bool fresh = !st.has_last || src.t_ns == 0 || src.t_ns != st.last_src_t;
    const bool gated = st.has_last && src.confidence < p.min_confidence;
    const bool advance = fresh && !gated;

    // auto_calibrate replaces the input range with the range seen so far once it is wide enough.
    float in_min = p.in_min, in_max = p.in_max;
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
            const bool reversed = p.in_min > p.in_max;
            in_min = reversed ? st.auto_max : st.auto_min;
            in_max = reversed ? st.auto_min : st.auto_max;
        }
    } else {
        st.auto_init = false;
    }

    float v = detail::shape_range(p, in_min, in_max, src.value, trace);
    if (!advance) {
        // A repeated or low-confidence sample holds the last output.
        if (trace) {
            trace->smoothed = st.last_smoothed;
            trace->final = st.last_final;
        }
        return Signal{st.last_final, src.confidence, src.t_ns};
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
    if (trace)
        trace->smoothed = v;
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
    if (trace)
        trace->final = v;

    st.has_last = true;
    st.last_src_t = src.t_ns;
    st.last_now = now_ns;
    st.last_smoothed = smoothed;
    st.last_final = v;
    return Signal{v, src.confidence, src.t_ns};
}

constexpr size_t kMaxCalibSamples = 16384;

// Acc is Engine::CalibAcc (a template, because that type is private).
template <class Acc> void record(Acc &a, float v) {
    auto &c = a.r;
    if (c.samples == 0) {
        c.min = c.max = v;
    } else {
        c.min = std::min(c.min, v);
        c.max = std::max(c.max, v);
    }
    c.samples++;
    if (a.skip > 0) {
        a.skip--;
        return;
    }
    a.skip = a.stride - 1;
    if (a.samples.size() >= kMaxCalibSamples) {
        // Keep every other sample and take half as many from now on.
        size_t j = 0;
        for (size_t i = 0; i < a.samples.size(); i += 2)
            a.samples[j++] = a.samples[i];
        a.samples.resize(j);
        a.stride *= 2;
        a.skip = a.stride - 1;
    }
    a.samples.push_back(v);
}

float percentile_of(std::vector<float> &sorted, double pct) {
    if (sorted.empty())
        return 0;
    const double pos = pct / 100.0 * double(sorted.size() - 1);
    const size_t lo = size_t(pos);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    return float(sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - double(lo)));
}

}

void Engine::run(const Signal *raw, size_t n, uint64_t now_ns, Signal *mapped, Signal *source, Trace *traces) {
    if (!plan_)
        return;
    Plan &plan = *plan_;
    if (plan.correction || plan.eye_cal)
        plan.scratch.assign(raw, raw + n);
    if (plan.correction) {
        // The corrected outputs replace their raw values for everything below (maps, combines, calibration).
        const FaceCorrection &fc = profile_.correction;
        const size_t stride = fc.inputs.size() + 1;
        const float lo = std::min(fc.out_min, fc.out_max), hi = std::max(fc.out_min, fc.out_max);
        for (size_t o = 0; o < plan.corr_out.size(); o++) {
            const int oi = plan.corr_out[o];
            if (oi < 0 || size_t(oi) >= n)
                continue;
            const float *w = fc.weights.data() + o * stride;
            float v = w[stride - 1];
            for (size_t i = 0; i < plan.corr_in.size(); i++) {
                const int ii = plan.corr_in[i];
                if (ii >= 0 && size_t(ii) < n)
                    v += w[i] * raw[ii].value;
            }
            v = std::clamp(v, lo, hi);
            Signal &s = plan.scratch[size_t(oi)];
            s.value += (v - s.value) * fc.mix;
        }
    }
    if (plan.eye_cal) {
        for (int e = 0; e < 2; e++) {
            float *v[5];
            for (int k = 0; k < 5; k++) {
                const int i = plan.eye_raw[e][k];
                v[k] = i >= 0 && size_t(i) < n ? &plan.scratch[size_t(i)].value : nullptr;
            }
            apply_eye_calibration(profile_.eye_calibration.eyes[size_t(e)], v[0], v[1], v[2], v[3], v[4]);
        }
    }
    if (plan.correction || plan.eye_cal)
        raw = plan.scratch.data();
    const auto at = [&](uint32_t i) { return i < n ? raw[i] : Signal{}; };
    for (size_t i = 0; i < plan.items.size(); i++) {
        const Plan::Item &item = plan.items[i];
        Trace *trace = traces ? &traces[i] : nullptr;
        if (!item.map) {
            const Signal s = at(uint32_t(item.raw));
            mapped[i] = s;
            if (source)
                source[i] = s;
            fill_trace(trace, s.value);
            if (item.calib)
                record(*item.calib, s.value);
            continue;
        }
        // 1. source and combine steps
        Signal s = at(item.src);
        for (uint32_t k = item.step_begin; k < item.step_end; k++) {
            const Plan::Step &step = plan.steps[k];
            const Signal b = at(step.idx);
            s.value = combine(step.op, s.value, b.value * step.scale, step.weight);
            s.confidence = std::min(s.confidence, b.confidence);
            s.t_ns = std::max(s.t_ns, b.t_ns);
        }
        if (source)
            source[i] = s;
        if (item.calib)
            record(*item.calib, s.value);
        mapped[i] = map_value(*item.map, *item.st, s, now_ns, trace);
    }
    link_eyes(mapped, traces, now_ns);
}

namespace {

float smoothstep(float e0, float e1, float x) {
    if (e1 <= e0)
        return x < e0 ? 0.0f : 1.0f;
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}

// The blend factor of a first-order filter with time constant tau over dt (1 = jump to the target).
float follow(double dt, float tau) {
    if (dt <= 0)
        return 1;
    return tau <= 1e-4f ? 1.0f : float(1.0 - std::exp(-dt / double(tau)));
}

}

void Engine::link_eyes(Signal *mapped, Trace *traces, uint64_t now_ns) {
    const EyeLink &L = profile_.eye_link;
    if (profile_.bypass || !plan_)
        return;
    if (L.lid == LidLink::Independent && L.gaze == GazeLink::Independent && !L.closed_follows && !L.link_widen &&
        !L.link_squint && L.blink_couple_ms <= 0) {
        link_.reset();
        return;
    }
    if (!link_)
        link_ = std::make_unique<LinkState>();
    LinkState &st = *link_;
    double dt = st.last_ns && now_ns > st.last_ns ? double(now_ns - st.last_ns) * 1e-9 : 0;
    dt = std::min(dt, 0.5);
    st.last_ns = now_ns;

    const int *eye = plan_->eye;
    const auto val = [&](int slot) -> float * { return eye[slot] >= 0 ? &mapped[eye[slot]].value : nullptr; };
    float *lid_l = val(Plan::kLL), *lid_r = val(Plan::kRL);
    // How open each eye is before the link, for the gaze weights.
    const float open_l = lid_l ? std::clamp(*lid_l, 0.0f, 1.0f) : 1.0f;
    const float open_r = lid_r ? std::clamp(*lid_r, 0.0f, 1.0f) : 1.0f;

    // Moves both values toward their middle by the weight w: 1 = equal, 0 = unchanged.
    const auto couple = [&](float *l, float *r, float &w, float below, bool average) {
        if (!l || !r)
            return;
        const float gap = *r - *l;
        float target = average ? 1.0f : 1.0f - smoothstep(below, below * L.sync_ratio, std::fabs(gap));
        if (w < 0 || target < w)
            w = target;   // Lets go at once, so a wink is not delayed.
        else
            w += (target - w) * follow(dt, L.sync_engage_s);
        *l += w * gap / 2;
        *r -= w * gap / 2;
    };
    if (L.lid != LidLink::Independent)
        couple(lid_l, lid_r, st.lid_w, L.sync_below, L.lid == LidLink::Average);
    if (L.blink_couple_ms > 0 && lid_l && lid_r) {
        const float lo = std::min(*lid_l, *lid_r), hi = std::max(*lid_l, *lid_r);
        if (lo < 0.35f && hi > 0.6f) {
            if (!st.lopsided_since)
                st.lopsided_since = now_ns ? now_ns : 1;
            // A short lopsided close is a blink that one eye's tracking saw late: close both.
            if (double(now_ns - st.lopsided_since) < double(L.blink_couple_ms) * 1e6)
                *lid_l = *lid_r = lo;
        } else {
            st.lopsided_since = 0;
        }
    }
    if (L.link_widen)
        couple(val(Plan::kLW), val(Plan::kRW), st.widen_w, 0.10f, false);
    if (L.link_squint)
        couple(val(Plan::kLS), val(Plan::kRS), st.squint_w, 0.10f, false);

    float *xl = val(Plan::kLX), *yl = val(Plan::kLY), *xr = val(Plan::kRX), *yr = val(Plan::kRY);
    if (xl && xr && yl && yr && (L.gaze != GazeLink::Independent || L.closed_follows)) {
        const bool l_open = open_l >= L.closed_below, r_open = open_r >= L.closed_below;
        if (L.closed_follows) {
            if (l_open && r_open) {
                // Learn the usual difference between the eyes while both are open.
                const float a = st.off_init ? follow(dt, 0.3f) : 1.0f;
                st.off_x += (*xl - *xr - st.off_x) * a;
                st.off_y += (*yl - *yr - st.off_y) * a;
                st.off_init = true;
            } else if (!l_open && r_open) {
                *xl = *xr + st.off_x;
                *yl = *yr + st.off_y;
            } else if (l_open && !r_open) {
                *xr = *xl - st.off_x;
                *yr = *yl - st.off_y;
            }
        }
        switch (L.gaze) {
        case GazeLink::Independent:
            break;
        case GazeLink::DominantLeft:
            *xr = *xl;
            *yr = *yl;
            break;
        case GazeLink::DominantRight:
            *xl = *xr;
            *yl = *yr;
            break;
        case GazeLink::Vergence:
        case GazeLink::Cyclopean: {
            const float mid = (*xl + *xr) / 2;
            float v = 0;
            if (L.gaze == GazeLink::Vergence) {
                // Inward turn: the left eye looks right of the right eye. Outward turn (divergence) is noise.
                const float measured = std::clamp((*xl - *xr) / 2 * L.vergence_gain, 0.0f, L.vergence_max);
                st.verg = st.verg_init ? st.verg + (measured - st.verg) * follow(dt, L.vergence_smooth_s) : measured;
                st.verg_init = true;
                v = st.verg;
            }
            *xl = mid + v;
            *xr = mid - v;
            if (L.shared_vertical) {
                float y;
                if (open_l < L.closed_below && open_r < L.closed_below && st.y_init)
                    y = st.last_y;   // Both eyes closed: hold.
                else
                    y = (*yl * open_l + *yr * open_r) / std::max(open_l + open_r, 1e-3f);
                st.last_y = y;
                st.y_init = true;
                *yl = *yr = y;
            }
            break;
        }
        }
        for (float *g : {xl, yl, xr, yr})
            *g = std::clamp(*g, -1.0f, 1.0f);
    }
    if (traces)
        for (int s = 0; s < Plan::kEyeSlots; s++)
            if (eye[s] >= 0)
                traces[eye[s]].final = mapped[eye[s]].value;
}

void Engine::process(const ExpressionState::Snapshot &raw, uint64_t now_ns, std::vector<Output> &out) {
    compile(raw.names);
    const size_t n = output_count();
    std::vector<Signal> mapped(n), source(n);
    std::vector<Trace> traces(n);
    run(raw.signals.data(), raw.signals.size(), now_ns, mapped.data(), source.data(), traces.data());
    out.clear();
    out.reserve(n);
    for (size_t i = 0; i < n; i++)
        out.push_back(Output{plan_->out_names[i], source[i], mapped[i], traces[i], plan_->items[i].map != nullptr});
}

void Engine::calibrate_begin(const std::vector<std::string> &targets) {
    calib_.clear();
    std::vector<std::string> list = targets;
    if (list.empty())
        for (const auto &m : profile_.params)
            list.push_back(m.target);
    for (const auto &t : list)
        if (!t.empty() && !detail::is_internal(t))
            calib_[t].r.target = t;
    calibrating_ = true;
    dirty_ = true;   // The plan points at the calibration entries.
}

std::vector<Engine::CalibrationResult> Engine::calibration() const {
    std::vector<CalibrationResult> out;
    for (const auto &[t, a] : calib_) {
        CalibrationResult c = a.r;
        std::vector<float> s = a.samples;
        std::sort(s.begin(), s.end());
        c.p5 = percentile_of(s, 5);
        c.p20 = percentile_of(s, 20);
        c.p50 = percentile_of(s, 50);
        c.p80 = percentile_of(s, 80);
        c.p95 = percentile_of(s, 95);
        out.push_back(c);
    }
    return out;
}

std::vector<Engine::CalibrationResult> Engine::calibrate_end(bool apply) {
    auto results = calibration();
    calibrating_ = false;
    calib_.clear();
    dirty_ = true;
    if (!apply)
        return results;
    Profile p = profile_;
    for (const auto &c : results) {
        // p5..p95 ignores blinks and glitches; with few samples the plain range is all there is.
        const bool robust = c.samples >= 20;
        const float lo = robust ? c.p5 : c.min, hi = robust ? c.p95 : c.max;
        if (c.samples < 2 || hi - lo < detail::kMinCalibrationSpan)
            continue;
        auto it = std::find_if(p.params.begin(), p.params.end(), [&](const ParamMap &m) { return m.target == c.target; });
        if (it == p.params.end()) {
            p.params.push_back(default_for(c.target));
            it = std::prev(p.params.end());
        }
        // Keep the direction of a reversed range.
        const bool reversed = it->in_min > it->in_max;
        it->in_min = reversed ? hi : lo;
        it->in_max = reversed ? lo : hi;
        // A centre outside the new range would fold the mapping; drop it.
        if (it->use_center && (it->in_center <= std::min(lo, hi) || it->in_center >= std::max(lo, hi)))
            it->use_center = false;
    }
    set_profile(std::move(p));
    return results;
}

}
