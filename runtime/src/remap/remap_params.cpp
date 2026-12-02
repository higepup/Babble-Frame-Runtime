// The enum names, the defaults, the UI schema and the JSON form of ParamMap and Profile.

#include "remap/remap.h"
#include "remap/remap_internal.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>
#include <sstream>

namespace babble::remap {

using json = nlohmann::json;

namespace {

struct CurveName {
    Curve c;
    const char *name, *label;
};
constexpr CurveName kCurves[] = {
    {Curve::Linear, "linear", "Linear"},          {Curve::Gamma, "gamma", "Gamma"},
    {Curve::SmoothStep, "smoothstep", "Smooth step"}, {Curve::EaseIn, "ease_in", "Ease in"},
    {Curve::EaseOut, "ease_out", "Ease out"},     {Curve::Sigmoid, "sigmoid", "S-curve"},
    {Curve::Expo, "expo", "Exponential"},         {Curve::Points, "points", "Custom points"},
};
struct CombineName {
    Combine c;
    const char *name, *label;
};
constexpr CombineName kCombines[] = {
    {Combine::None, "none", "None"},         {Combine::Max, "max", "Max"},
    {Combine::Min, "min", "Min"},            {Combine::Average, "average", "Average"},
    {Combine::Add, "add", "Add"},            {Combine::Subtract, "subtract", "Subtract (a - b)"},
    {Combine::Multiply, "multiply", "Multiply"},
};
struct SmoothingName {
    Smoothing s;
    const char *name, *label;
};
constexpr SmoothingName kSmoothings[] = {
    {Smoothing::None, "none", "None"},
    {Smoothing::Ema, "ema", "Exponential moving average"},
    {Smoothing::OneEuro, "one_euro", "One Euro"},
};

// Compares ignoring case and treats '-' and ' ' like '_'.
std::string fold(const std::string &s) {
    std::string out;
    for (char ch : s)
        out += ch == '-' || ch == ' ' ? '_' : char(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

bool fail(std::string *error, const std::string &msg) {
    if (error)
        *error = msg;
    return false;
}

std::string fmt(float v) {
    std::ostringstream ss;
    ss << v;
    return ss.str();
}

}

const char *to_string(Curve c) {
    for (const auto &e : kCurves)
        if (e.c == c)
            return e.name;
    return "linear";
}

const char *to_string(Combine c) {
    for (const auto &e : kCombines)
        if (e.c == c)
            return e.name;
    return "none";
}

const char *to_string(Smoothing s) {
    for (const auto &e : kSmoothings)
        if (e.s == s)
            return e.name;
    return "none";
}

std::optional<Curve> curve_from_string(const std::string &s) {
    const std::string f = fold(s);
    for (const auto &e : kCurves)
        if (f == e.name || (f == "smooth_step" && e.c == Curve::SmoothStep) || (f == "easein" && e.c == Curve::EaseIn) ||
            (f == "easeout" && e.c == Curve::EaseOut))
            return e.c;
    return std::nullopt;
}

std::optional<Combine> combine_from_string(const std::string &s) {
    const std::string f = fold(s);
    for (const auto &e : kCombines)
        if (f == e.name)
            return e.c;
    return std::nullopt;
}

std::optional<Smoothing> smoothing_from_string(const std::string &s) {
    const std::string f = fold(s);
    for (const auto &e : kSmoothings)
        if (f == e.name || (f == "oneeuro" && e.s == Smoothing::OneEuro))
            return e.s;
    return std::nullopt;
}

bool is_signed_signal(const std::string &name) {
    const auto ends = [&](const char *suffix) {
        const size_t n = std::char_traits<char>::length(suffix);
        return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
    };
    return ends("EyeX") || ends("EyeY");
}

ParamMap default_for(const std::string &target) {
    ParamMap p;
    p.target = target;
    if (is_signed_signal(target)) {
        p.in_min = -1;
        p.out_min = -1;
    }
    return p;
}

namespace detail {

bool validate(const ParamMap &p, std::string *error) {
    if (p.target.empty())
        return fail(error, "target: must not be empty");
    if (is_internal(p.target))
        return fail(error, "target: internal signals ('_' prefix) cannot be remapped");
    const auto finite = [](double v) { return std::isfinite(v); };
    const std::pair<const char *, float> numbers[] = {
        {"mute_value", p.mute_value}, {"in_min", p.in_min},         {"in_max", p.in_max},
        {"deadzone", p.deadzone},     {"ceiling", p.ceiling},       {"curve_amount", p.curve_amount},
        {"gain", p.gain},             {"offset", p.offset},         {"out_min", p.out_min},
        {"out_max", p.out_max},       {"ema_alpha", p.ema_alpha},   {"max_speed", p.max_speed},
        {"combine_weight", p.combine_weight}, {"center_deadzone", p.center_deadzone}, {"mix", p.mix},
        {"min_confidence", p.min_confidence}, {"ema_alpha_fall", p.ema_alpha_fall},
        {"max_speed_fall", p.max_speed_fall}, {"hysteresis", p.hysteresis}, {"snap", p.snap},
    };
    for (const auto &[key, v] : numbers)
        if (!finite(v))
            return fail(error, std::string(key) + ": must be a finite number");
    const struct {
        const char *key;
        float v, lo, hi;
    } ranges[] = {
        {"deadzone", p.deadzone, 0, 1},
        {"ceiling", p.ceiling, 0, 1},
        {"ema_alpha", p.ema_alpha, 0, 1},
        {"combine_weight", p.combine_weight, 0, 1},
        {"center_deadzone", p.center_deadzone, 0, 0.45f},
        {"mix", p.mix, 0, 1},
        {"min_confidence", p.min_confidence, 0, 1},
        {"ema_alpha_fall", p.ema_alpha_fall, 0, 1},
        {"hysteresis", p.hysteresis, 0, 1},
        {"snap", p.snap, 0, 0.5f},
    };
    for (const auto &r : ranges)
        if (r.v < r.lo || r.v > r.hi)
            return fail(error, std::string(r.key) + ": must be in " + fmt(r.lo) + ".." + fmt(r.hi));
    if (p.max_speed < 0)
        return fail(error, "max_speed: must not be negative");
    if (p.max_speed_fall < 0)
        return fail(error, "max_speed_fall: must not be negative");
    if (!finite(p.one_euro.min_cutoff) || p.one_euro.min_cutoff <= 0)
        return fail(error, "one_euro.min_cutoff: must be greater than 0");
    if (!finite(p.one_euro.beta) || p.one_euro.beta < 0)
        return fail(error, "one_euro.beta: must not be negative");
    if (!finite(p.one_euro.d_cutoff) || p.one_euro.d_cutoff <= 0)
        return fail(error, "one_euro.d_cutoff: must be greater than 0");
    for (const auto &[x, y] : p.points)
        if (!finite(x) || !finite(y) || x < 0 || x > 1)
            return fail(error, "points: each point needs a finite x in 0..1 and a finite y");
    return true;
}

}

// The schema -----------------------------------------------------------------------------------------------------

namespace {

json number(const char *key, const char *label, const char *group, const char *hint, double min, double max,
            double step) {
    return {{"key", key}, {"label", label}, {"group", group}, {"hint", hint}, {"kind", "number"},
            {"min", min}, {"max", max},     {"step", step}};
}

json boolean(const char *key, const char *label, const char *group, const char *hint) {
    return {{"key", key}, {"label", label}, {"group", group}, {"hint", hint}, {"kind", "bool"}};
}

template <class Table>
json choice(const char *key, const char *label, const char *group, const char *hint, const Table &table) {
    json options = json::array(), labels = json::array();
    for (const auto &e : table) {
        options.push_back(e.name);
        labels.push_back(e.label);
    }
    return {{"key", key},   {"label", label}, {"group", group},  {"hint", hint},
            {"kind", "choice"}, {"options", options}, {"labels", labels}};
}

json with(json e, const char *key, json value) {
    e[key] = std::move(value);
    return e;
}

json show_if(json e, const char *key, json value) { return with(std::move(e), "show_if", json{{key, value}}); }

}

json param_schema() {
    json s = json::array();
    // Source
    s.push_back({{"key", "source"},
                 {"label", "Source"},
                 {"group", "Source"},
                 {"hint", "The input signal. Empty uses the output's own signal."},
                 {"kind", "signal"}});
    s.push_back(choice("combine", "Combine", "Source", "Combines the source with a second signal.", kCombines));
    s.push_back({{"key", "source_b"},
                 {"label", "Second source"},
                 {"group", "Source"},
                 {"hint", "The second input for Combine."},
                 {"kind", "signal"}});
    s.push_back(show_if(number("combine_weight", "Second source weight", "Source",
                               "For Average: 0 = only the source, 0.5 = plain average, 1 = only the second source "
                               "(like the VRCFT eyelid blend).",
                               0, 1, 0.01),
                        "combine", "average"));
    s.push_back(boolean("enabled", "Enabled", "Source", "Off passes the source value through unchanged."));
    s.push_back(boolean("mute", "Mute", "Source", "Always outputs the mute value."));
    s.push_back(show_if(with(number("mute_value", "Mute value", "Source", "The value sent while muted.", 0, 1, 0.01),
                             "signed_min", -1),
                        "mute", true));
    // Input
    s.push_back(with(number("in_min", "Input min", "Input", "The raw value that maps to 0 (Baballonia lower bound).",
                            0, 1, 0.01),
                     "signed_min", -1));
    s.push_back(with(number("in_max", "Input max", "Input", "The raw value that maps to 1 (Baballonia upper bound).",
                            0, 1, 0.01),
                     "signed_min", -1));
    s.push_back(boolean("clamp_input", "Clamp input", "Input", "Clamps the normalized value to 0..1."));
    s.push_back(boolean("auto_calibrate", "Auto calibrate", "Input",
                        "Widens the input range to the lowest and highest source values seen so far."));
    s.push_back(number("min_confidence", "Min confidence", "Input",
                       "Holds the last output while the tracking confidence is below this.", 0, 1, 0.01));
    s.push_back(number("deadzone", "Deadzone", "Input", "Normalized values below this become 0.", 0, 1, 0.01));
    s.push_back(number("ceiling", "Ceiling", "Input", "Normalized values above this become 1.", 0, 1, 0.01));
    s.push_back(number("center_deadzone", "Center deadzone", "Input",
                       "Normalized values this close to the middle become the middle (for gaze).", 0, 0.45, 0.01));
    // Shape
    s.push_back(boolean("invert", "Invert", "Shape", "Flips the normalized value (1 - v)."));
    s.push_back(choice("curve", "Curve", "Shape", "The response curve.", kCurves));
    s.push_back(number("curve_amount", "Curve amount", "Shape",
                       "Gamma: exponent (above 1 suppresses small values). S-curve: steepness. Exponential: "
                       "bend (negative boosts small values).",
                       -10, 10, 0.05));
    s.push_back(show_if({{"key", "points"},
                         {"label", "Curve points"},
                         {"group", "Shape"},
                         {"hint", "Points (x, y) of a piecewise linear curve; (0, 0) and (1, 1) are implied."},
                         {"kind", "points"}},
                        "curve", "points"));
    s.push_back(number("gain", "Gain", "Shape", "Multiplies the shaped value (VRCFT/Baballonia multiplier).", 0, 5,
                       0.01));
    s.push_back(number("offset", "Offset", "Shape", "Added after the gain.", -1, 1, 0.01));
    // Output
    s.push_back(with(number("out_min", "Output min", "Output", "The output for 0.", 0, 1, 0.01), "signed_min", -1));
    s.push_back(with(number("out_max", "Output max", "Output", "The output for 1.", 0, 1, 0.01), "signed_min", -1));
    s.push_back(boolean("clamp_output", "Clamp output", "Output", "Clamps the output to the output range."));
    s.push_back(number("mix", "Strength", "Output",
                       "Blends the mapped value with the source value: 1 = fully mapped, 0 = unchanged.", 0, 1, 0.01));
    s.push_back(number("snap", "Snap to ends", "Output",
                       "Outputs within this fraction of the range from either end snap to that end.", 0, 0.5, 0.01));
    // Smoothing
    s.push_back(choice("smoothing", "Smoothing", "Smoothing", "The filter over time.", kSmoothings));
    s.push_back(show_if(number("ema_alpha", "EMA weight", "Smoothing",
                               "The weight of each new value (1 = no smoothing, lower = smoother).", 0, 1, 0.01),
                        "smoothing", "ema"));
    s.push_back(show_if(number("ema_alpha_fall", "EMA weight falling", "Smoothing",
                               "The weight while the value falls, 0 = the same as EMA weight.", 0, 1, 0.01),
                        "smoothing", "ema"));
    s.push_back(show_if({{"key", "one_euro"},
                         {"label", "One Euro"},
                         {"group", "Smoothing"},
                         {"hint", "min_cutoff (Hz, lower = less jitter), beta (higher = less lag when moving fast), "
                                  "d_cutoff (Hz)."},
                         {"kind", "one_euro"}},
                        "smoothing", "one_euro"));
    s.push_back(number("hysteresis", "Hysteresis", "Smoothing",
                       "Ignores changes smaller than this fraction of the output range.", 0, 0.2, 0.005));
    s.push_back(number("max_speed", "Max speed", "Smoothing", "The most the output can change per second, 0 = off.",
                       0, 20, 0.1));
    s.push_back(number("max_speed_fall", "Max speed falling", "Smoothing",
                       "The limit while the value falls, 0 = the same as Max speed.", 0, 20, 0.1));
    return s;
}

// JSON ---------------------------------------------------------------------------------------------------------------

json to_json(const ParamMap &p) {
    json points = json::array();
    for (const auto &[x, y] : p.points)
        points.push_back({x, y});
    return {
        {"target", p.target},
        {"source", p.source},
        {"source_b", p.source_b},
        {"combine", to_string(p.combine)},
        {"combine_weight", p.combine_weight},
        {"enabled", p.enabled},
        {"mute", p.mute},
        {"mute_value", p.mute_value},
        {"in_min", p.in_min},
        {"in_max", p.in_max},
        {"clamp_input", p.clamp_input},
        {"auto_calibrate", p.auto_calibrate},
        {"min_confidence", p.min_confidence},
        {"deadzone", p.deadzone},
        {"ceiling", p.ceiling},
        {"center_deadzone", p.center_deadzone},
        {"invert", p.invert},
        {"curve", to_string(p.curve)},
        {"curve_amount", p.curve_amount},
        {"points", points},
        {"gain", p.gain},
        {"offset", p.offset},
        {"out_min", p.out_min},
        {"out_max", p.out_max},
        {"clamp_output", p.clamp_output},
        {"mix", p.mix},
        {"snap", p.snap},
        {"smoothing", to_string(p.smoothing)},
        {"ema_alpha", p.ema_alpha},
        {"ema_alpha_fall", p.ema_alpha_fall},
        {"one_euro",
         {{"min_cutoff", p.one_euro.min_cutoff}, {"beta", p.one_euro.beta}, {"d_cutoff", p.one_euro.d_cutoff}}},
        {"hysteresis", p.hysteresis},
        {"max_speed", p.max_speed},
        {"max_speed_fall", p.max_speed_fall},
    };
}

namespace {

// Reads the optional keys of one JSON object and keeps the first error.
class Reader {
public:
    Reader(const json &j, std::string *error) : j_(j), error_(error) {}
    bool ok() const { return ok_; }
    bool fail(const std::string &msg) {
        if (ok_ && error_)
            *error_ = msg;
        ok_ = false;
        return false;
    }

    const json *find(const char *key) const {
        const auto it = j_.find(key);
        return it == j_.end() || it->is_null() ? nullptr : &*it;
    }
    template <class T> void num(const char *key, T &out) {
        if (const json *v = find(key)) {
            if (!v->is_number())
                fail(std::string(key) + ": expected a number");
            else
                out = v->get<T>();
        }
    }
    void flag(const char *key, bool &out) {
        if (const json *v = find(key)) {
            if (!v->is_boolean())
                fail(std::string(key) + ": expected true or false");
            else
                out = v->get<bool>();
        }
    }
    void str(const char *key, std::string &out) {
        if (const json *v = find(key)) {
            if (!v->is_string())
                fail(std::string(key) + ": expected a string");
            else
                out = v->get<std::string>();
        }
    }
    template <class T, class F> void named(const char *key, T &out, F parse) {
        if (const json *v = find(key)) {
            std::optional<T> r;
            if (v->is_string())
                r = parse(v->get<std::string>());
            if (!r)
                fail(std::string(key) + ": unknown value " + v->dump());
            else
                out = *r;
        }
    }

private:
    const json &j_;
    std::string *error_;
    bool ok_ = true;
};

}

std::optional<ParamMap> param_from_json(const json &j, std::string *error) {
    if (!j.is_object()) {
        fail(error, "expected an object");
        return std::nullopt;
    }
    const auto t = j.find("target");
    if (t == j.end() || !t->is_string() || t->get<std::string>().empty()) {
        fail(error, "target: expected a non-empty string");
        return std::nullopt;
    }
    ParamMap p = default_for(t->get<std::string>());
    Reader r(j, error);
    r.str("source", p.source);
    r.str("source_b", p.source_b);
    r.named("combine", p.combine, combine_from_string);
    r.num("combine_weight", p.combine_weight);
    r.flag("enabled", p.enabled);
    r.flag("mute", p.mute);
    r.num("mute_value", p.mute_value);
    r.num("in_min", p.in_min);
    r.num("in_max", p.in_max);
    r.flag("clamp_input", p.clamp_input);
    r.flag("auto_calibrate", p.auto_calibrate);
    r.num("min_confidence", p.min_confidence);
    r.num("deadzone", p.deadzone);
    r.num("ceiling", p.ceiling);
    r.num("center_deadzone", p.center_deadzone);
    r.flag("invert", p.invert);
    r.named("curve", p.curve, curve_from_string);
    r.num("curve_amount", p.curve_amount);
    if (const json *v = r.find("points")) {
        p.points.clear();
        if (!v->is_array())
            r.fail("points: expected an array of [x, y] pairs");
        else
            for (const auto &pt : *v) {
                if (!pt.is_array() || pt.size() != 2 || !pt[0].is_number() || !pt[1].is_number()) {
                    r.fail("points: expected an array of [x, y] pairs");
                    break;
                }
                p.points.emplace_back(pt[0].get<float>(), pt[1].get<float>());
            }
        std::stable_sort(p.points.begin(), p.points.end(),
                         [](const auto &a, const auto &b) { return a.first < b.first; });
    }
    r.num("gain", p.gain);
    r.num("offset", p.offset);
    r.num("out_min", p.out_min);
    r.num("out_max", p.out_max);
    r.flag("clamp_output", p.clamp_output);
    r.num("mix", p.mix);
    r.num("snap", p.snap);
    r.named("smoothing", p.smoothing, smoothing_from_string);
    r.num("ema_alpha", p.ema_alpha);
    r.num("ema_alpha_fall", p.ema_alpha_fall);
    if (const json *v = r.find("one_euro")) {
        if (!v->is_object()) {
            r.fail("one_euro: expected an object");
        } else {
            Reader e(*v, error);
            e.num("min_cutoff", p.one_euro.min_cutoff);
            e.num("beta", p.one_euro.beta);
            e.num("d_cutoff", p.one_euro.d_cutoff);
            if (!e.ok())
                r.fail(error ? "one_euro." + *error : "one_euro");
        }
    }
    r.num("hysteresis", p.hysteresis);
    r.num("max_speed", p.max_speed);
    r.num("max_speed_fall", p.max_speed_fall);
    if (!r.ok() || !detail::validate(p, error))
        return std::nullopt;
    return p;
}

json to_json(const Profile &p) {
    json params = json::array();
    for (const auto &m : p.params)
        params.push_back(to_json(m));
    return {{"name", p.name}, {"bypass", p.bypass}, {"params", params}, {"hidden", p.hidden}};
}

std::optional<Profile> profile_from_json(const json &j, std::string *error) {
    if (!j.is_object()) {
        fail(error, "expected an object");
        return std::nullopt;
    }
    Profile p;
    Reader r(j, error);
    r.str("name", p.name);
    r.flag("bypass", p.bypass);
    if (!r.ok())
        return std::nullopt;

    std::set<std::string> targets;
    const auto add = [&](json item, const std::string &where) {
        std::string err;
        auto m = param_from_json(item, &err);
        if (!m)
            return fail(error, where + ": " + err);
        if (!targets.insert(m->target).second)
            return fail(error, where + ": duplicate target " + m->target);
        p.params.push_back(std::move(*m));
        return true;
    };
    if (const json *v = r.find("params")) {
        if (v->is_array()) {
            for (size_t i = 0; i < v->size(); i++)
                if (!add((*v)[i], "params[" + std::to_string(i) + "]"))
                    return std::nullopt;
        } else if (v->is_object()) {
            // The object form is keyed by target.
            for (const auto &[key, item] : v->items()) {
                json m = item;
                if (m.is_object() && !m.contains("target"))
                    m["target"] = key;
                if (!add(m, "params." + key))
                    return std::nullopt;
            }
        } else {
            fail(error, "params: expected an array");
            return std::nullopt;
        }
    }
    if (const json *v = r.find("hidden")) {
        if (!v->is_array()) {
            fail(error, "hidden: expected an array of signal names");
            return std::nullopt;
        }
        for (const auto &h : *v) {
            if (!h.is_string()) {
                fail(error, "hidden: expected an array of signal names");
                return std::nullopt;
            }
            const auto name = h.get<std::string>();
            if (std::find(p.hidden.begin(), p.hidden.end(), name) == p.hidden.end())
                p.hidden.push_back(name);
        }
    }
    return p;
}

}
