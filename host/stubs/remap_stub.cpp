// Stand-in for runtime/src/remap until the real module is merged (deleted at integration). It implements the remap.h
// interface simply but plausibly, so the web UI and the simulator can run on the host.
#include "remap/remap.h"

#include "core/threading.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>

namespace babble::remap {

using json = nlohmann::json;

namespace {
constexpr const char *kCurves[] = {"linear", "gamma", "smoothstep", "ease_in", "ease_out", "sigmoid", "expo", "points"};
constexpr const char *kCombines[] = {"none", "max", "min", "average", "add", "subtract", "multiply"};
constexpr const char *kSmoothings[] = {"none", "ema", "one_euro"};

template <size_t N> int index_of(const char *const (&names)[N], const std::string &s) {
    for (size_t i = 0; i < N; i++)
        if (s == names[i])
            return int(i);
    return -1;
}
}

const char *to_string(Curve c) { return kCurves[int(c)]; }
const char *to_string(Combine c) { return kCombines[int(c)]; }
const char *to_string(Smoothing s) { return kSmoothings[int(s)]; }
std::optional<Curve> curve_from_string(const std::string &s) {
    const int i = index_of(kCurves, s);
    return i < 0 ? std::nullopt : std::optional(Curve(i));
}
std::optional<Combine> combine_from_string(const std::string &s) {
    const int i = index_of(kCombines, s);
    return i < 0 ? std::nullopt : std::optional(Combine(i));
}
std::optional<Smoothing> smoothing_from_string(const std::string &s) {
    const int i = index_of(kSmoothings, s);
    return i < 0 ? std::nullopt : std::optional(Smoothing(i));
}

bool is_signed_signal(const std::string &n) {
    return n.size() > 4 && (n.ends_with("EyeX") || n.ends_with("EyeY"));
}

ParamMap default_for(const std::string &target) {
    ParamMap p;
    p.target = target;
    if (is_signed_signal(target))
        p.in_min = p.out_min = -1;
    return p;
}

json param_schema() {
    auto num = [](const char *key, const char *label, const char *group, double mn, double mx, double step,
                  const char *hint = "") {
        return json{{"key", key}, {"label", label}, {"group", group}, {"kind", "number"}, {"min", mn}, {"max", mx},
                    {"step", step}, {"hint", hint}};
    };
    auto flag = [](const char *key, const char *label, const char *group, const char *hint = "") {
        return json{{"key", key}, {"label", label}, {"group", group}, {"kind", "bool"}, {"hint", hint}};
    };
    json s = json::array();
    s.push_back(flag("enabled", "Enabled", "Source", "Off passes the source through unchanged"));
    s.push_back({{"key", "source"}, {"label", "Source"}, {"group", "Source"}, {"kind", "signal"},
                 {"hint", "Empty = the target itself"}});
    s.push_back({{"key", "combine"}, {"label", "Combine"}, {"group", "Source"}, {"kind", "choice"},
                 {"options", kCombines}, {"labels", {"None", "Max", "Min", "Average", "Add", "Subtract", "Multiply"}}});
    s.push_back({{"key", "source_b"}, {"label", "Source B"}, {"group", "Source"}, {"kind", "signal"},
                 {"show_if", {{"combine", {"max", "min", "average", "add", "subtract", "multiply"}}}}});
    s.push_back(flag("mute", "Mute", "Source"));
    s.push_back(num("mute_value", "Mute value", "Source", -1, 1, 0.01));
    s.back()["show_if"] = {{"mute", true}};
    s.push_back(num("in_min", "Input min", "Input", 0, 1, 0.01));
    s.back()["signed_min"] = -1;
    s.push_back(num("in_max", "Input max", "Input", 0, 1, 0.01));
    s.push_back(flag("clamp_input", "Clamp input", "Input"));
    s.push_back(num("deadzone", "Deadzone", "Input", 0, 1, 0.01, "Below this the value is 0"));
    s.push_back(num("ceiling", "Ceiling", "Input", 0, 1, 0.01, "Above this the value is 1"));
    s.push_back(flag("invert", "Invert", "Shape"));
    s.push_back({{"key", "curve"}, {"label", "Curve"}, {"group", "Shape"}, {"kind", "choice"}, {"options", kCurves},
                 {"labels", {"Linear", "Gamma", "Smooth step", "Ease in", "Ease out", "Sigmoid", "Expo", "Points"}}});
    s.push_back(num("curve_amount", "Curve amount", "Shape", -10, 10, 0.05));
    s.back()["show_if"] = {{"curve", {"gamma", "sigmoid", "expo"}}};
    s.push_back({{"key", "points"}, {"label", "Points"}, {"group", "Shape"}, {"kind", "points"},
                 {"show_if", {{"curve", "points"}}}});
    s.push_back(num("gain", "Gain", "Output", 0, 4, 0.01));
    s.push_back(num("offset", "Offset", "Output", -1, 1, 0.01));
    s.push_back(num("out_min", "Output min", "Output", 0, 1, 0.01));
    s.back()["signed_min"] = -1;
    s.push_back(num("out_max", "Output max", "Output", 0, 1, 0.01));
    s.push_back(flag("clamp_output", "Clamp output", "Output"));
    s.push_back({{"key", "smoothing"}, {"label", "Smoothing"}, {"group", "Smoothing"}, {"kind", "choice"},
                 {"options", kSmoothings}, {"labels", {"None", "EMA", "One Euro"}}});
    s.push_back(num("ema_alpha", "EMA alpha", "Smoothing", 0.01, 1, 0.01, "Weight of the new value"));
    s.back()["show_if"] = {{"smoothing", "ema"}};
    s.push_back({{"key", "one_euro"}, {"label", "One Euro"}, {"group", "Smoothing"}, {"kind", "one_euro"},
                 {"show_if", {{"smoothing", "one_euro"}}}});
    s.push_back(num("max_speed", "Max speed", "Smoothing", 0, 50, 0.5, "Units per second, 0 = off"));
    return s;
}

json to_json(const ParamMap &p) {
    json pts = json::array();
    for (const auto &[x, y] : p.points)
        pts.push_back({x, y});
    return {{"target", p.target}, {"source", p.source}, {"source_b", p.source_b}, {"combine", to_string(p.combine)},
            {"enabled", p.enabled}, {"mute", p.mute}, {"mute_value", p.mute_value}, {"in_min", p.in_min},
            {"in_max", p.in_max}, {"clamp_input", p.clamp_input}, {"deadzone", p.deadzone}, {"ceiling", p.ceiling},
            {"invert", p.invert}, {"curve", to_string(p.curve)}, {"curve_amount", p.curve_amount}, {"points", pts},
            {"gain", p.gain}, {"offset", p.offset}, {"out_min", p.out_min}, {"out_max", p.out_max},
            {"clamp_output", p.clamp_output}, {"smoothing", to_string(p.smoothing)}, {"ema_alpha", p.ema_alpha},
            {"one_euro", {{"min_cutoff", p.one_euro.min_cutoff}, {"beta", p.one_euro.beta},
                          {"d_cutoff", p.one_euro.d_cutoff}}},
            {"max_speed", p.max_speed}};
}

std::optional<ParamMap> param_from_json(const json &j, std::string *error) {
    if (!j.is_object() || !j.contains("target") || !j["target"].is_string()) {
        if (error)
            *error = "a param needs a target";
        return std::nullopt;
    }
    try {
        ParamMap p = default_for(j["target"].get<std::string>());
        p.source = j.value("source", p.source);
        p.source_b = j.value("source_b", p.source_b);
        if (j.contains("combine")) {
            auto c = combine_from_string(j["combine"].get<std::string>());
            if (!c)
                throw std::runtime_error("bad combine");
            p.combine = *c;
        }
        p.enabled = j.value("enabled", p.enabled);
        p.mute = j.value("mute", p.mute);
        p.mute_value = j.value("mute_value", p.mute_value);
        p.in_min = j.value("in_min", p.in_min);
        p.in_max = j.value("in_max", p.in_max);
        p.clamp_input = j.value("clamp_input", p.clamp_input);
        p.deadzone = j.value("deadzone", p.deadzone);
        p.ceiling = j.value("ceiling", p.ceiling);
        p.invert = j.value("invert", p.invert);
        if (j.contains("curve")) {
            auto c = curve_from_string(j["curve"].get<std::string>());
            if (!c)
                throw std::runtime_error("bad curve");
            p.curve = *c;
        }
        p.curve_amount = j.value("curve_amount", p.curve_amount);
        if (j.contains("points"))
            for (const auto &pt : j["points"])
                p.points.emplace_back(pt.at(0).get<float>(), pt.at(1).get<float>());
        std::sort(p.points.begin(), p.points.end());
        p.gain = j.value("gain", p.gain);
        p.offset = j.value("offset", p.offset);
        p.out_min = j.value("out_min", p.out_min);
        p.out_max = j.value("out_max", p.out_max);
        p.clamp_output = j.value("clamp_output", p.clamp_output);
        if (j.contains("smoothing")) {
            auto s = smoothing_from_string(j["smoothing"].get<std::string>());
            if (!s)
                throw std::runtime_error("bad smoothing");
            p.smoothing = *s;
        }
        p.ema_alpha = j.value("ema_alpha", p.ema_alpha);
        if (j.contains("one_euro")) {
            const auto &o = j["one_euro"];
            p.one_euro.min_cutoff = o.value("min_cutoff", p.one_euro.min_cutoff);
            p.one_euro.beta = o.value("beta", p.one_euro.beta);
            p.one_euro.d_cutoff = o.value("d_cutoff", p.one_euro.d_cutoff);
        }
        p.max_speed = j.value("max_speed", p.max_speed);
        return p;
    } catch (const std::exception &e) {
        if (error)
            *error = e.what();
        return std::nullopt;
    }
}

json to_json(const Profile &p) {
    json params = json::array();
    for (const auto &m : p.params)
        params.push_back(to_json(m));
    return {{"name", p.name}, {"bypass", p.bypass}, {"params", params}, {"hidden", p.hidden}};
}

std::optional<Profile> profile_from_json(const json &j, std::string *error) {
    if (!j.is_object()) {
        if (error)
            *error = "a profile is an object";
        return std::nullopt;
    }
    Profile p;
    p.name = j.value("name", p.name);
    p.bypass = j.value("bypass", false);
    if (j.contains("params"))
        for (const auto &m : j["params"]) {
            auto pm = param_from_json(m, error);
            if (!pm)
                return std::nullopt;
            p.params.erase(std::remove_if(p.params.begin(), p.params.end(),
                                          [&](const ParamMap &x) { return x.target == pm->target; }),
                           p.params.end());
            p.params.push_back(*pm);
        }
    if (j.contains("hidden"))
        p.hidden = j["hidden"].get<std::vector<std::string>>();
    return p;
}

float combine(Combine c, float a, float b) {
    switch (c) {
    case Combine::None: return a;
    case Combine::Max: return std::max(a, b);
    case Combine::Min: return std::min(a, b);
    case Combine::Average: return (a + b) / 2;
    case Combine::Add: return a + b;
    case Combine::Subtract: return a - b;
    case Combine::Multiply: return a * b;
    }
    return a;
}

float shape(const ParamMap &p, float v, Trace *t) {
    Trace tr;
    tr.source = v;
    if (!p.enabled) {
        tr.normalized = tr.deadzoned = tr.curved = tr.gained = tr.output = v;
        if (t)
            *t = tr;
        return v;
    }
    const bool sig = p.in_min < 0;   // A signed signal maps -1..1 around 0.
    float n = p.in_max != p.in_min ? (v - p.in_min) / (p.in_max - p.in_min) : 0;
    if (p.clamp_input)
        n = std::clamp(n, 0.f, 1.f);
    tr.normalized = n;
    float d = n;
    if (p.ceiling > p.deadzone) {
        if (sig) {
            float c = 2 * d - 1, a = std::abs(c);
            a = a <= p.deadzone ? 0 : a >= p.ceiling ? 1 : (a - p.deadzone) / (p.ceiling - p.deadzone);
            d = (std::copysign(a, c) + 1) / 2;
        } else {
            d = d <= p.deadzone ? 0 : d >= p.ceiling ? 1 : (d - p.deadzone) / (p.ceiling - p.deadzone);
        }
    }
    tr.deadzoned = d;
    if (p.invert)
        d = 1 - d;
    float c = d, a = p.curve_amount;
    switch (p.curve) {
    case Curve::Linear: break;
    case Curve::Gamma: c = std::pow(std::max(d, 0.f), std::max(a, 0.01f)); break;
    case Curve::SmoothStep: c = d * d * (3 - 2 * d); break;
    case Curve::EaseIn: c = 1 - std::cos(d * 1.5707963f); break;
    case Curve::EaseOut: c = std::sin(d * 1.5707963f); break;
    case Curve::Sigmoid: {
        const float k = std::max(a, 0.1f) * 4;
        auto s = [&](float x) { return 1 / (1 + std::exp(-k * (x - 0.5f))); };
        c = (s(d) - s(0)) / (s(1) - s(0));
        break;
    }
    case Curve::Expo: c = std::abs(a) < 1e-3f ? d : (std::exp(a * d) - 1) / (std::exp(a) - 1); break;
    case Curve::Points: {
        std::vector<std::pair<float, float>> pts = {{0.f, 0.f}};
        pts.insert(pts.end(), p.points.begin(), p.points.end());
        pts.push_back({1.f, 1.f});
        for (size_t i = 1; i < pts.size(); i++)
            if (d <= pts[i].first) {
                const auto [x0, y0] = pts[i - 1];
                const auto [x1, y1] = pts[i];
                c = x1 > x0 ? y0 + (y1 - y0) * (d - x0) / (x1 - x0) : y1;
                break;
            }
        break;
    }
    }
    tr.curved = c;
    const float g = c * p.gain + p.offset;
    tr.gained = g;
    float o = p.out_min + g * (p.out_max - p.out_min);
    if (p.clamp_output)
        o = std::clamp(o, std::min(p.out_min, p.out_max), std::max(p.out_min, p.out_max));
    if (p.mute)
        o = p.mute_value;
    tr.output = tr.smoothed = tr.final = o;
    if (t)
        *t = tr;
    return o;
}

struct Engine::State {
    float value = 0;
    uint64_t t_ns = 0;
    bool init = false;
    OneEuro euro{1};
};

void Engine::set_profile(Profile p) { profile_ = std::move(p); }
void Engine::reset_filters() { state_.clear(); }

void Engine::process(const ExpressionState::Snapshot &raw, uint64_t now_ns, std::vector<Output> &out) {
    out.clear();
    std::map<std::string, float> values;
    for (size_t i = 0; i < raw.names.size(); i++)
        values[raw.names[i]] = raw.signals[i].value;
    std::map<std::string, const ParamMap *> maps;
    for (const auto &p : profile_.params)
        maps[p.target] = &p;
    std::vector<std::string> targets = raw.names;
    for (const auto &p : profile_.params)
        if (!values.count(p.target))
            targets.push_back(p.target);
    for (const auto &name : targets) {
        if (std::find(profile_.hidden.begin(), profile_.hidden.end(), name) != profile_.hidden.end())
            continue;
        Output o;
        o.name = name;
        const auto it = maps.find(name);
        const ParamMap *pm = profile_.bypass || name.empty() || name[0] == '_' || it == maps.end() ? nullptr
                                                                                                    : it->second;
        auto get = [&](const std::string &n) {
            const auto v = values.find(n);
            return v == values.end() ? 0.f : v->second;
        };
        if (!pm) {
            o.raw.value = o.mapped.value = get(name);
            o.trace.source = o.trace.normalized = o.trace.deadzoned = o.trace.curved = o.trace.gained = o.raw.value;
            o.trace.output = o.trace.smoothed = o.trace.final = o.raw.value;
        } else {
            o.has_map = true;
            float v = get(pm->source.empty() ? name : pm->source);
            if (pm->combine != Combine::None)
                v = combine(pm->combine, v, get(pm->source_b));
            o.raw.value = v;
            float y = shape(*pm, v, &o.trace);
            auto &st = state_[name];
            if (!st)
                st = std::make_shared<State>();
            const double dt = st->init ? double(now_ns - st->t_ns) / 1e9 : 0;
            if (pm->enabled && st->init) {
                if (pm->smoothing == Smoothing::Ema)
                    y = st->value + pm->ema_alpha * (y - st->value);
                else if (pm->smoothing == Smoothing::OneEuro) {
                    if (!(st->euro.params() == pm->one_euro))
                        st->euro = OneEuro(1, pm->one_euro);
                    y = float(st->euro.apply(double(y), dt));
                }
            }
            o.trace.smoothed = y;
            if (pm->enabled && st->init && pm->max_speed > 0) {
                const float step = float(pm->max_speed * dt);
                y = std::clamp(y, st->value - step, st->value + step);
            }
            o.trace.final = y;
            o.mapped.value = y;
            st->value = y;
            st->t_ns = now_ns;
            st->init = true;
        }
        o.raw.t_ns = o.mapped.t_ns = now_ns;
        o.raw.confidence = o.mapped.confidence = 1;
        if (calibrating_) {
            auto c = calib_.find(name);
            if (c != calib_.end()) {
                auto &r = c->second;
                r.min = r.samples ? std::min(r.min, o.raw.value) : o.raw.value;
                r.max = r.samples ? std::max(r.max, o.raw.value) : o.raw.value;
                r.samples++;
            }
        }
        out.push_back(std::move(o));
    }
}

void Engine::calibrate_begin(const std::vector<std::string> &targets) {
    calib_.clear();
    std::vector<std::string> t = targets;
    if (t.empty())
        for (const auto &p : profile_.params)
            t.push_back(p.target);
    for (const auto &n : t)
        calib_[n] = CalibrationResult{n, 0, 0, 0};
    calibrating_ = true;
}

std::vector<Engine::CalibrationResult> Engine::calibration() const {
    std::vector<CalibrationResult> out;
    for (const auto &[n, r] : calib_)
        out.push_back(r);
    return out;
}

std::vector<Engine::CalibrationResult> Engine::calibrate_end(bool apply) {
    auto out = calibration();
    calibrating_ = false;
    if (apply)
        for (const auto &r : out) {
            if (r.samples < 10 || r.max - r.min < 0.05f)
                continue;
            auto it = std::find_if(profile_.params.begin(), profile_.params.end(),
                                   [&](const ParamMap &p) { return p.target == r.target; });
            if (it == profile_.params.end()) {
                profile_.params.push_back(default_for(r.target));
                it = profile_.params.end() - 1;
            }
            it->in_min = r.min;
            it->in_max = r.max;
        }
    calib_.clear();
    return out;
}

RemapStage::RemapStage(const ExpressionState &raw, ExpressionState &mapped, ThreadSpec spec)
    : raw_(raw), mapped_(mapped), spec_(std::make_unique<ThreadSpec>(std::move(spec))) {}
RemapStage::~RemapStage() { stop(); }

void RemapStage::start() {
    stop_ = false;
    thread_ = start_thread(*spec_, [this] { run(); });
}

void RemapStage::stop() {
    stop_ = true;
    if (thread_.joinable())
        thread_.join();
}

void RemapStage::run() {
    uint64_t seq = 0;
    ExpressionState::Snapshot snap;
    std::vector<Engine::Output> out;
    std::vector<std::pair<SignalId, Signal>> batch;
    while (!stop_) {
        const uint64_t s = raw_.wait_update(seq, std::chrono::milliseconds(100));
        if (s == seq)
            continue;
        seq = s;
        raw_.snapshot(snap);
        std::lock_guard lock(mutex_);
        const uint64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch()).count();
        engine_.process(snap, now, out);
        batch.clear();
        for (const auto &o : out) {
            auto it = mapped_ids_.find(o.name);
            if (it == mapped_ids_.end())
                it = mapped_ids_.emplace(o.name, mapped_.add_signal(o.name)).first;
            batch.push_back({it->second, o.mapped});
        }
        mapped_.update(batch);
        debug_.seq++;
        debug_.t_ns = now;
        debug_.outputs = out;
        updates_++;
    }
}

void RemapStage::set_profile(Profile p) {
    std::lock_guard lock(mutex_);
    engine_.set_profile(std::move(p));
}

Profile RemapStage::profile() const {
    std::lock_guard lock(mutex_);
    return engine_.profile();
}

bool RemapStage::set_param(const ParamMap &p, std::string *error) {
    if (p.target.empty()) {
        if (error)
            *error = "empty target";
        return false;
    }
    std::lock_guard lock(mutex_);
    Profile prof = engine_.profile();
    auto it = std::find_if(prof.params.begin(), prof.params.end(),
                           [&](const ParamMap &x) { return x.target == p.target; });
    if (it != prof.params.end())
        *it = p;
    else
        prof.params.push_back(p);
    engine_.set_profile(std::move(prof));
    return true;
}

bool RemapStage::remove_param(const std::string &target) {
    std::lock_guard lock(mutex_);
    Profile prof = engine_.profile();
    const size_t before = prof.params.size();
    std::erase_if(prof.params, [&](const ParamMap &x) { return x.target == target; });
    const bool removed = prof.params.size() != before;
    engine_.set_profile(std::move(prof));
    return removed;
}

void RemapStage::set_bypass(bool on) {
    std::lock_guard lock(mutex_);
    Profile prof = engine_.profile();
    prof.bypass = on;
    engine_.set_profile(std::move(prof));
}

void RemapStage::calibrate_begin(const std::vector<std::string> &targets) {
    std::lock_guard lock(mutex_);
    engine_.calibrate_begin(targets);
}
std::vector<Engine::CalibrationResult> RemapStage::calibration() const {
    std::lock_guard lock(mutex_);
    return engine_.calibration();
}
std::vector<Engine::CalibrationResult> RemapStage::calibrate_end(bool apply) {
    std::lock_guard lock(mutex_);
    return engine_.calibrate_end(apply);
}
bool RemapStage::calibrating() const {
    std::lock_guard lock(mutex_);
    return engine_.calibrating();
}

RemapStage::Debug RemapStage::debug() const {
    std::lock_guard lock(mutex_);
    return debug_;
}

ProfileStore::ProfileStore(std::filesystem::path dir) : dir_(std::move(dir)) {
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
}

std::vector<std::string> ProfileStore::list() const {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto &e : std::filesystem::directory_iterator(dir_, ec))
        if (e.path().extension() == ".json")
            out.push_back(e.path().stem().string());
    std::sort(out.begin(), out.end());
    return out;
}

std::optional<Profile> ProfileStore::load(const std::string &name, std::string *error) const {
    if (!valid_name(name)) {
        if (error)
            *error = "invalid name";
        return std::nullopt;
    }
    std::ifstream in(dir_ / (name + ".json"));
    if (!in) {
        if (error)
            *error = "no such profile";
        return std::nullopt;
    }
    const json j = json::parse(in, nullptr, false);
    auto p = profile_from_json(j, error);
    if (p)
        p->name = name;
    return p;
}

bool ProfileStore::save(const Profile &p, std::string *error) const {
    if (!valid_name(p.name)) {
        if (error)
            *error = "invalid name";
        return false;
    }
    std::ofstream out(dir_ / (p.name + ".json"));
    out << to_json(p).dump(2);
    return bool(out);
}

bool ProfileStore::remove(const std::string &name) const {
    std::error_code ec;
    return valid_name(name) && std::filesystem::remove(dir_ / (name + ".json"), ec);
}

std::string ProfileStore::active() const {
    std::ifstream in(dir_ / "active.txt");
    std::string n;
    std::getline(in, n);
    return valid_name(n) ? n : "default";
}

bool ProfileStore::set_active(const std::string &name) const {
    std::ofstream out(dir_ / "active.txt");
    out << name << "\n";
    return bool(out);
}

bool ProfileStore::valid_name(const std::string &n) {
    if (n.empty() || n.size() > 64 || n[0] == '.')
        return false;
    return std::all_of(n.begin(), n.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == ' ' || c == '_' || c == '.' || c == '-';
    });
}

}
