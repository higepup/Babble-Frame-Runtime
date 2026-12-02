#include "osc_router/osc_router_internal.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>

#include <arpa/inet.h>

namespace babble::oscr {

using json = nlohmann::json;

namespace {

void set_error(std::string *error, std::string msg) {
    if (error)
        *error = std::move(msg);
}

}

// ---- Groups ----

const char *to_string(Group g) {
    switch (g) {
    case Group::Face:
        return "face";
    case Group::Eye:
        return "eye";
    default:
        return "all";
    }
}

std::optional<Group> group_from_string(const std::string &s) {
    if (s == "all")
        return Group::All;
    if (s == "face")
        return Group::Face;
    if (s == "eye")
        return Group::Eye;
    return std::nullopt;
}

Group classify(std::string_view signal) {
    if (signal.find("Eye") != std::string_view::npos || signal.starts_with("Pupil") || signal.starts_with("Gaze"))
        return Group::Eye;
    return Group::Face;
}

const std::vector<std::string> &known_signals() {
    static const std::vector<std::string> names = {
        // Eye.
        "LeftEyeLid", "RightEyeLid", "LeftEyeWiden", "RightEyeWiden", "LeftEyeDilation", "RightEyeDilation",
        "LeftEyeSquint", "RightEyeSquint", "LeftEyeX", "LeftEyeY", "RightEyeX", "RightEyeY",
        // Face, as model/babble_mono_face.h kShapes.
        "cheekPuffLeft", "cheekPuffRight", "cheekSuckLeft", "cheekSuckRight", "jawOpen", "jawForward", "jawLeft",
        "jawRight", "noseSneerLeft", "noseSneerRight", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
        "mouthRollUpper", "mouthRollLower", "mouthShrugUpper", "mouthShrugLower", "mouthClose", "mouthSmileLeft",
        "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight",
        "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
        "mouthPressRight", "mouthStretchLeft", "mouthStretchRight", "tongueOut", "tongueUp", "tongueDown",
        "tongueLeft", "tongueRight", "tongueRoll", "tongueBendDown", "tongueCurlUp", "tongueSquish", "tongueFlat",
        "tongueTwistLeft", "tongueTwistRight",
    };
    return names;
}

// ---- Expressions ----

namespace {

struct FuncInfo {
    const char *name;
    Op op;
    int min_args, max_args;   // max_args -1 = any.
};
constexpr FuncInfo kFuncs[] = {
    {"avg", Op::Avg, 1, -1},  {"max", Op::Max, 1, -1},    {"min", Op::Min, 1, -1}, {"sum", Op::Sum, 1, -1},
    {"sub", Op::Sub, 2, 2},   {"mul", Op::Mul, 2, 2},     {"inv", Op::Inv, 1, 1},  {"neg", Op::Neg, 1, 1},
    {"abs", Op::Abs, 1, 1},   {"clamp", Op::Clamp, 3, 3}, {"pos", Op::Pos, 1, 1},  {"negpart", Op::NegPart, 1, 1},
};
constexpr size_t kMaxExprLen = 2048;
constexpr int kMaxDepth = 32;

bool ident_start(char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; }
bool ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

bool valid_signal_name(std::string_view s) {
    if (s.empty() || !std::isalpha(static_cast<unsigned char>(s[0])))
        return false;
    for (char c : s)
        if (!ident_char(c))
            return false;
    return true;
}

class Parser {
public:
    explicit Parser(const std::string &t) : t_(t) {}

    std::optional<Expr> parse(std::string *error) {
        if (t_.size() > kMaxExprLen)
            return fail(error, "the expression is too long");
        skip();
        if (pos_ >= t_.size())
            return fail(error, "empty expression");
        auto e = expr(0);
        if (!e)
            return fail(error, err_);
        skip();
        if (pos_ < t_.size())
            return fail(error, "unexpected '" + std::string(1, t_[pos_]) + "' at " + std::to_string(pos_ + 1));
        return e;
    }

private:
    std::optional<Expr> fail(std::string *error, const std::string &msg) {
        set_error(error, msg);
        return std::nullopt;
    }
    std::optional<Expr> err(std::string msg) {
        if (err_.empty())
            err_ = std::move(msg);
        return std::nullopt;
    }
    void skip() {
        while (pos_ < t_.size() && std::isspace(static_cast<unsigned char>(t_[pos_])))
            pos_++;
    }
    bool number_start() const {
        const char c = t_[pos_];
        if (std::isdigit(static_cast<unsigned char>(c)) || c == '.')
            return true;
        if ((c == '-' || c == '+') && pos_ + 1 < t_.size())
            return std::isdigit(static_cast<unsigned char>(t_[pos_ + 1])) || t_[pos_ + 1] == '.';
        return false;
    }

    std::optional<Expr> expr(int depth) {
        if (depth > kMaxDepth)
            return err("the expression is nested too deeply");
        skip();
        if (pos_ >= t_.size())
            return err("unexpected end of the expression");
        if (number_start()) {
            const char *begin = t_.c_str() + pos_;
            char *end = nullptr;
            const float v = std::strtof(begin, &end);
            if (end == begin || !std::isfinite(v))
                return err("bad number at " + std::to_string(pos_ + 1));
            pos_ += size_t(end - begin);
            Expr e;
            e.op = Op::Const;
            e.value = v;
            return e;
        }
        if (!ident_start(t_[pos_]))
            return err("unexpected '" + std::string(1, t_[pos_]) + "' at " + std::to_string(pos_ + 1));
        const size_t start = pos_;
        while (pos_ < t_.size() && ident_char(t_[pos_]))
            pos_++;
        std::string name = t_.substr(start, pos_ - start);
        skip();
        if (pos_ < t_.size() && t_[pos_] == '(')
            return call(name, depth);
        if (name[0] == '_')
            return err("'" + name + "' is an internal signal and cannot be sent");
        Expr e;
        e.op = Op::Signal;
        e.name = std::move(name);
        return e;
    }

    std::optional<Expr> call(const std::string &name, int depth) {
        const FuncInfo *f = nullptr;
        for (const auto &fi : kFuncs)
            if (name == fi.name)
                f = &fi;
        if (!f)
            return err("unknown function '" + name + "'");
        pos_++;   // '('
        Expr e;
        e.op = f->op;
        skip();
        if (pos_ < t_.size() && t_[pos_] == ')') {
            pos_++;
        } else {
            for (;;) {
                auto a = expr(depth + 1);
                if (!a)
                    return std::nullopt;
                e.args.push_back(std::move(*a));
                skip();
                if (pos_ < t_.size() && t_[pos_] == ',') {
                    pos_++;
                    continue;
                }
                if (pos_ < t_.size() && t_[pos_] == ')') {
                    pos_++;
                    break;
                }
                return err("expected ',' or ')' at " + std::to_string(pos_ + 1));
            }
        }
        const int n = int(e.args.size());
        if (n < f->min_args || (f->max_args >= 0 && n > f->max_args)) {
            std::string want = f->max_args < 0                ? "at least " + std::to_string(f->min_args)
                               : f->min_args == f->max_args ? std::to_string(f->min_args)
                                                            : std::to_string(f->min_args) + ".." +
                                                                  std::to_string(f->max_args);
            return err(name + "() takes " + want + (f->max_args == 1 ? " argument" : " arguments"));
        }
        return e;
    }

    const std::string &t_;
    size_t pos_ = 0;
    std::string err_;
};

void collect_signals(const Expr &e, std::vector<std::string> &out) {
    if (e.op == Op::Signal && std::find(out.begin(), out.end(), e.name) == out.end())
        out.push_back(e.name);
    for (const auto &a : e.args)
        collect_signals(a, out);
}

const char *op_name(Op op) {
    for (const auto &f : kFuncs)
        if (f.op == op)
            return f.name;
    return "?";
}

}

std::shared_ptr<const Expr> parse_expr(const std::string &text, std::string *error) {
    Parser p(text);
    auto e = p.parse(error);
    if (!e)
        return nullptr;
    return std::make_shared<const Expr>(std::move(*e));
}

std::optional<float> eval(const Expr &e, const std::map<std::string, float, std::less<>> &values) {
    return eval_with(e, [&](const Expr &leaf) -> std::optional<float> {
        auto it = values.find(leaf.name);
        if (it == values.end())
            return std::nullopt;
        return it->second;
    });
}

std::vector<std::string> expr_signals(const Expr &e) {
    std::vector<std::string> out;
    collect_signals(e, out);
    return out;
}

std::string format_value(float v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.4g", double(v));
    return buf;
}

std::string to_string(const Expr &e) {
    if (e.op == Op::Const)
        return format_value(e.value);
    if (e.op == Op::Signal)
        return e.name;
    std::string s = op_name(e.op);
    s += '(';
    for (size_t i = 0; i < e.args.size(); i++) {
        if (i)
            s += ", ";
        s += to_string(e.args[i]);
    }
    s += ')';
    return s;
}

// ---- Values and the wire format ----

const char *to_string(ValueType t) {
    switch (t) {
    case ValueType::Bool:
        return "bool";
    case ValueType::Int:
        return "int";
    case ValueType::Binary:
        return "binary";
    default:
        return "float";
    }
}

std::optional<ValueType> value_type_from_string(const std::string &s) {
    if (s == "float")
        return ValueType::Float;
    if (s == "bool")
        return ValueType::Bool;
    if (s == "int")
        return ValueType::Int;
    if (s == "binary")
        return ValueType::Binary;
    return std::nullopt;
}

Wire to_wire(const Mapping &m, float v) {
    Wire w;
    switch (m.type) {
    case ValueType::Float:
        w.tag = 'f';
        w.f = v;
        break;
    case ValueType::Bool:
        w.tag = v >= 0.5f ? 'T' : 'F';
        break;
    case ValueType::Int:
        w.tag = 'i';
        w.i = int32_t(std::lround(std::clamp(v, -2147483520.0f, 2147483520.0f)));
        break;
    case ValueType::Binary: {
        bool on;
        if (m.bit < 0) {
            on = v < 0;
        } else {
            // The same as VRCFaceTracking's BinaryBaseParameter: truncate |v| * 2^bits, all bits on near 1.
            const float a = std::fabs(v);
            const int bits = std::clamp(m.bits, 1, 8);
            on = a > 0.99999f || ((int(a * float(1 << bits)) >> m.bit) & 1);
        }
        w.tag = on ? 'T' : 'F';
        break;
    }
    }
    return w;
}

size_t encode(std::string_view address, const Wire &w, uint8_t *out, size_t cap) {
    const size_t addr_len = (address.size() + 4) & ~size_t(3);
    const bool has_data = w.tag == 'f' || w.tag == 'i';
    const size_t total = addr_len + 4 + (has_data ? 4 : 0);
    if (total > cap)
        return 0;
    memcpy(out, address.data(), address.size());
    memset(out + address.size(), 0, addr_len - address.size());
    out[addr_len] = ',';
    out[addr_len + 1] = uint8_t(w.tag);
    out[addr_len + 2] = 0;
    out[addr_len + 3] = 0;
    if (has_data) {
        uint32_t bits;
        if (w.tag == 'f')
            memcpy(&bits, &w.f, 4);
        else
            memcpy(&bits, &w.i, 4);
        bits = __builtin_bswap32(bits);
        memcpy(out + addr_len + 4, &bits, 4);
    }
    return total;
}

// ---- Mappings ----

bool valid_osc_address(std::string_view a) {
    if (a.size() < 2 || a[0] != '/' || a.back() == '/' || a.size() > 255)
        return false;
    char prev = 0;
    for (char c : a) {
        if (c < 33 || c > 126 || strchr("#*,?[]{}", c))
            return false;
        if (c == '/' && prev == '/')
            return false;
        prev = c;
    }
    return true;
}

namespace {

std::string substitute(const std::string &address, const std::string &prefix) {
    std::string out = address;
    for (size_t at = out.find("{prefix}"); at != std::string::npos; at = out.find("{prefix}", at + prefix.size()))
        out.replace(at, 8, prefix);
    return out;
}

bool valid_prefix(const std::string &p) { return p.empty() || valid_osc_address(p); }

bool check_mapping(const Mapping &m, std::string *error) {
    if (!valid_osc_address(substitute(m.address, ""))) {
        set_error(error, "'" + m.address + "' is not a valid OSC address");
        return false;
    }
    std::string e;
    if (!parse_expr(m.expr, &e)) {
        set_error(error, m.address + ": " + e);
        return false;
    }
    if (!std::isfinite(m.scale) || !std::isfinite(m.offset)) {
        set_error(error, m.address + ": scale and offset must be finite");
        return false;
    }
    if (m.type == ValueType::Binary && (m.bits < 1 || m.bits > 8 || m.bit < -1 || m.bit >= m.bits)) {
        set_error(error, m.address + ": a binary mapping needs bits 1..8 and bit -1..bits-1");
        return false;
    }
    return true;
}

}

json to_json(const Mapping &m) {
    json j = {{"address", m.address}, {"expr", m.expr}, {"scale", m.scale}, {"offset", m.offset},
              {"type", to_string(m.type)}};
    if (m.type == ValueType::Binary) {
        j["bit"] = m.bit;
        j["bits"] = m.bits;
    }
    return j;
}

std::optional<Mapping> mapping_from_json(const json &j, std::string *error) {
    if (!j.is_object()) {
        set_error(error, "a mapping must be an object");
        return std::nullopt;
    }
    Mapping m;
    try {
        if (!j.contains("address") || !j["address"].is_string() || !j.contains("expr") || !j["expr"].is_string()) {
            set_error(error, "a mapping needs the strings 'address' and 'expr'");
            return std::nullopt;
        }
        m.address = j["address"].get<std::string>();
        m.expr = j["expr"].get<std::string>();
        for (auto [key, field] : {std::pair{"scale", &m.scale}, std::pair{"offset", &m.offset}}) {
            if (!j.contains(key))
                continue;
            if (!j[key].is_number()) {
                set_error(error, m.address + ": '" + key + "' must be a number");
                return std::nullopt;
            }
            *field = j[key].get<float>();
        }
        if (j.contains("type")) {
            auto t = j["type"].is_string() ? value_type_from_string(j["type"].get<std::string>()) : std::nullopt;
            if (!t) {
                set_error(error, m.address + ": 'type' must be float, bool, int or binary");
                return std::nullopt;
            }
            m.type = *t;
        }
        for (auto [key, field] : {std::pair{"bit", &m.bit}, std::pair{"bits", &m.bits}}) {
            if (!j.contains(key))
                continue;
            if (!j[key].is_number_integer()) {
                set_error(error, m.address + ": '" + key + "' must be an integer");
                return std::nullopt;
            }
            *field = j[key].get<int>();
        }
    } catch (const std::exception &e) {
        set_error(error, e.what());
        return std::nullopt;
    }
    if (!check_mapping(m, error))
        return std::nullopt;
    return m;
}

Group mapping_group(const Mapping &m) {
    auto e = parse_expr(m.expr);
    if (!e)
        return Group::All;
    bool eye = false, face = false;
    for (const auto &s : expr_signals(*e))
        (classify(s) == Group::Eye ? eye : face) = true;
    if (eye && !face)
        return Group::Eye;
    if (face && !eye)
        return Group::Face;
    return Group::All;
}

namespace {

bool in_group(const Mapping &m, Group g) {
    if (g == Group::All)
        return true;
    const Group mg = mapping_group(m);
    if (mg == g)
        return true;
    if (mg != Group::All)
        return false;
    auto e = parse_expr(m.expr);
    return e && expr_signals(*e).empty();   // A constant goes to every group.
}

// ---- Built-in layouts ----

struct Param {
    const char *name;
    const char *expr;
    bool is_signed = false;
    bool gaze = false;   // Gaze stays float in the binary layout.
};

// VRCFaceTracking v2 avatar parameters from the signals that the runtime has.
const std::vector<Param> &vrcft_params() {
    static const std::vector<Param> p = {
        // Eye gaze, -1..1.
        {"EyeLeftX", "LeftEyeX", true, true},
        {"EyeLeftY", "LeftEyeY", true, true},
        {"EyeRightX", "RightEyeX", true, true},
        {"EyeRightY", "RightEyeY", true, true},
        {"EyeX", "avg(LeftEyeX, RightEyeX)", true, true},
        {"EyeY", "avg(LeftEyeY, RightEyeY)", true, true},
        // The v2 lid is 0..0.75 openness and 0.75..1 widen, as VRCFT combines Openness and EyeWide.
        {"EyeLidLeft", "sum(mul(LeftEyeLid, 0.75), mul(LeftEyeWiden, 0.25))"},
        {"EyeLidRight", "sum(mul(RightEyeLid, 0.75), mul(RightEyeWiden, 0.25))"},
        {"EyeLid", "avg(sum(mul(LeftEyeLid, 0.75), mul(LeftEyeWiden, 0.25)), "
                   "sum(mul(RightEyeLid, 0.75), mul(RightEyeWiden, 0.25)))"},
        {"EyeSquintLeft", "LeftEyeSquint"},
        {"EyeSquintRight", "RightEyeSquint"},
        {"EyeSquint", "avg(LeftEyeSquint, RightEyeSquint)"},
        {"PupilDilation", "avg(LeftEyeDilation, RightEyeDilation)"},
        // Jaw and cheeks.
        {"JawOpen", "jawOpen"},
        {"MouthClosed", "mouthClose"},
        {"JawX", "sub(jawRight, jawLeft)", true},
        {"JawZ", "jawForward", true},
        {"CheekPuffSuckLeft", "sub(cheekPuffLeft, cheekSuckLeft)", true},
        {"CheekPuffSuckRight", "sub(cheekPuffRight, cheekSuckRight)", true},
        {"CheekPuffSuck", "sub(avg(cheekPuffLeft, cheekPuffRight), avg(cheekSuckLeft, cheekSuckRight))", true},
        {"NoseSneerLeft", "noseSneerLeft"},
        {"NoseSneerRight", "noseSneerRight"},
        {"NoseSneer", "avg(noseSneerLeft, noseSneerRight)"},
        // Lips.
        {"LipSuckUpperLeft", "mouthRollUpper"},
        {"LipSuckUpperRight", "mouthRollUpper"},
        {"LipSuckLowerLeft", "mouthRollLower"},
        {"LipSuckLowerRight", "mouthRollLower"},
        {"LipSuckUpper", "mouthRollUpper"},
        {"LipSuckLower", "mouthRollLower"},
        {"LipSuck", "avg(mouthRollUpper, mouthRollLower)"},
        {"LipFunnelUpperLeft", "mouthFunnel"},
        {"LipFunnelUpperRight", "mouthFunnel"},
        {"LipFunnelLowerLeft", "mouthFunnel"},
        {"LipFunnelLowerRight", "mouthFunnel"},
        {"LipFunnelUpper", "mouthFunnel"},
        {"LipFunnelLower", "mouthFunnel"},
        {"LipFunnel", "mouthFunnel"},
        {"LipPuckerUpperLeft", "mouthPucker"},
        {"LipPuckerUpperRight", "mouthPucker"},
        {"LipPuckerLowerLeft", "mouthPucker"},
        {"LipPuckerLowerRight", "mouthPucker"},
        {"LipPuckerUpper", "mouthPucker"},
        {"LipPuckerLower", "mouthPucker"},
        {"LipPucker", "mouthPucker"},
        // Mouth.
        {"MouthUpperUpLeft", "mouthUpperUpLeft"},
        {"MouthUpperUpRight", "mouthUpperUpRight"},
        {"MouthUpperUp", "avg(mouthUpperUpLeft, mouthUpperUpRight)"},
        {"MouthLowerDownLeft", "mouthLowerDownLeft"},
        {"MouthLowerDownRight", "mouthLowerDownRight"},
        {"MouthLowerDown", "avg(mouthLowerDownLeft, mouthLowerDownRight)"},
        {"MouthOpen", "avg(mouthUpperUpLeft, mouthUpperUpRight, mouthLowerDownLeft, mouthLowerDownRight)"},
        {"MouthUpperX", "sub(mouthRight, mouthLeft)", true},
        {"MouthLowerX", "sub(mouthRight, mouthLeft)", true},
        {"MouthX", "sub(mouthRight, mouthLeft)", true},
        {"MouthCornerPullLeft", "mouthSmileLeft"},
        {"MouthCornerPullRight", "mouthSmileRight"},
        {"MouthSmileLeft", "mouthSmileLeft"},
        {"MouthSmileRight", "mouthSmileRight"},
        {"MouthFrownLeft", "mouthFrownLeft"},
        {"MouthFrownRight", "mouthFrownRight"},
        {"MouthSadLeft", "mouthFrownLeft"},
        {"MouthSadRight", "mouthFrownRight"},
        {"SmileFrownLeft", "sub(mouthSmileLeft, mouthFrownLeft)", true},
        {"SmileFrownRight", "sub(mouthSmileRight, mouthFrownRight)", true},
        {"SmileFrown", "sub(avg(mouthSmileLeft, mouthSmileRight), avg(mouthFrownLeft, mouthFrownRight))", true},
        {"SmileSadLeft", "sub(mouthSmileLeft, mouthFrownLeft)", true},
        {"SmileSadRight", "sub(mouthSmileRight, mouthFrownRight)", true},
        {"SmileSad", "sub(avg(mouthSmileLeft, mouthSmileRight), avg(mouthFrownLeft, mouthFrownRight))", true},
        {"MouthDimpleLeft", "mouthDimpleLeft"},
        {"MouthDimpleRight", "mouthDimpleRight"},
        {"MouthStretchLeft", "mouthStretchLeft"},
        {"MouthStretchRight", "mouthStretchRight"},
        {"MouthPressLeft", "mouthPressLeft"},
        {"MouthPressRight", "mouthPressRight"},
        {"MouthRaiserUpper", "mouthShrugUpper"},
        {"MouthRaiserLower", "mouthShrugLower"},
        // Tongue.
        {"TongueOut", "tongueOut"},
        {"TongueX", "sub(tongueRight, tongueLeft)", true},
        {"TongueY", "sub(tongueUp, tongueDown)", true},
        {"TongueRoll", "tongueRoll"},
        {"TongueArchY", "sub(tongueCurlUp, tongueBendDown)", true},
        {"TongueShape", "sub(tongueFlat, tongueSquish)", true},
        {"TongueTwistLeft", "tongueTwistLeft"},
        {"TongueTwistRight", "tongueTwistRight"},
    };
    return p;
}

// EyeTrackVR's VRChat parameters (the legacy VRCFaceTracking v1 eye names). The legacy lid is 0..0.8 openness and
// 0.8..1 widen.
const std::vector<Param> &etvr_params() {
    static const std::vector<Param> p = {
        {"LeftEyeX", "LeftEyeX"},
        {"RightEyeX", "RightEyeX"},
        {"LeftEyeY", "LeftEyeY"},
        {"RightEyeY", "RightEyeY"},
        {"EyesX", "avg(LeftEyeX, RightEyeX)"},
        {"EyesY", "avg(LeftEyeY, RightEyeY)"},
        {"LeftEyeLid", "LeftEyeLid"},
        {"RightEyeLid", "RightEyeLid"},
        {"CombinedEyeLid", "avg(LeftEyeLid, RightEyeLid)"},
        {"LeftEyeLidExpanded", "sum(mul(LeftEyeLid, 0.8), mul(LeftEyeWiden, 0.2))"},
        {"RightEyeLidExpanded", "sum(mul(RightEyeLid, 0.8), mul(RightEyeWiden, 0.2))"},
        {"CombinedEyeLidExpanded", "avg(sum(mul(LeftEyeLid, 0.8), mul(LeftEyeWiden, 0.2)), "
                                   "sum(mul(RightEyeLid, 0.8), mul(RightEyeWiden, 0.2)))"},
        {"LeftEyeLidExpandedSqueeze", "sum(mul(LeftEyeLid, 0.8), mul(LeftEyeWiden, 0.2))"},
        {"RightEyeLidExpandedSqueeze", "sum(mul(RightEyeLid, 0.8), mul(RightEyeWiden, 0.2))"},
        {"CombinedEyeLidExpandedSqueeze", "avg(sum(mul(LeftEyeLid, 0.8), mul(LeftEyeWiden, 0.2)), "
                                          "sum(mul(RightEyeLid, 0.8), mul(RightEyeWiden, 0.2)))"},
        {"LeftEyeWiden", "LeftEyeWiden"},
        {"RightEyeWiden", "RightEyeWiden"},
        {"EyesWiden", "avg(LeftEyeWiden, RightEyeWiden)"},
        {"LeftEyeSqueeze", "LeftEyeSquint"},
        {"RightEyeSqueeze", "RightEyeSquint"},
        {"EyesSqueeze", "avg(LeftEyeSquint, RightEyeSquint)"},
        {"EyesDilation", "avg(LeftEyeDilation, RightEyeDilation)"},
    };
    return p;
}

// The signals for the per-signal layouts: the available ones, or the known ones if none is available yet.
std::vector<std::string> signal_list(const std::vector<std::string> &available) {
    const auto &src = available.empty() ? known_signals() : available;
    std::vector<std::string> out;
    for (const auto &s : src)
        if (valid_signal_name(s))   // This also drops internal signals ('_').
            out.push_back(s);
    return out;
}

void add_params(std::vector<Mapping> &out, const std::vector<Param> &params, const std::string &dir, Group group,
                int binary_bits) {
    for (const auto &p : params) {
        Mapping m;
        m.address = "{prefix}" + dir + p.name;
        m.expr = p.expr;
        if (!in_group(m, group))
            continue;
        if (binary_bits <= 0 || p.gaze) {
            out.push_back(std::move(m));
            continue;
        }
        for (int b = 0; b < binary_bits; b++) {
            Mapping bm = m;
            bm.address += std::to_string(1 << b);
            bm.type = ValueType::Binary;
            bm.bit = b;
            bm.bits = binary_bits;
            out.push_back(std::move(bm));
        }
        if (p.is_signed) {
            Mapping nm = m;
            nm.address += "Negative";
            nm.type = ValueType::Binary;
            nm.bit = -1;
            nm.bits = binary_bits;
            out.push_back(std::move(nm));
        }
    }
}

const std::vector<LayoutInfo> &layout_table() {
    static const std::vector<LayoutInfo> t = {
        {"vrcft_v2", "VRChat (VRCFT v2)",
         "VRChat avatar parameters with the VRCFaceTracking v2 names (FT/v2/JawOpen, EyeLidLeft, SmileFrownLeft, ...) "
         "sent straight to VRChat, without VRCFaceTracking.",
         "/avatar/parameters/FT", 9000},
        {"vrcft_v2_binary", "VRChat (VRCFT v2, binary)",
         "The VRCFT v2 parameters as binary bools (JawOpen1, JawOpen2, JawOpen4, ..., JawOpenNegative) for avatars that "
         "save synced bits. The bit count must match the avatar. Eye gaze stays float.",
         "/avatar/parameters/FT", 9000},
        {"baballonia", "Baballonia / VRCFT Babble module",
         "The Baballonia OSC format (<prefix>/<signal>) that the Babble module in VRCFaceTracking reads.", "", 8888},
        {"etvr", "EyeTrackVR / legacy eye",
         "EyeTrackVR's VRChat parameters (LeftEyeX, RightEyeX, EyesY, LeftEyeLidExpandedSqueeze, EyesDilation, ...).",
         "/avatar/parameters", 9000},
        {"resonite", "Plain OSC (in-world receivers)",
         "Plain floats at <prefix>/eye/<signal> and <prefix>/face/<signal>, for OSC receivers built in a world (such as "
         "Resonite's) or other apps. Resonite's own Babble driver reads the Babble OSC output instead.",
         "/babble", 9010},
        {"passthrough", "Passthrough", "Every signal of the group as <prefix>/<signal>.", "/babble", 9100},
    };
    return t;
}

const LayoutInfo *find_layout(const std::string &id) {
    for (const auto &l : layout_table())
        if (l.id == id)
            return &l;
    return nullptr;
}

}

std::vector<LayoutInfo> layouts() { return layout_table(); }

std::vector<Mapping> layout_mappings(const std::string &id, Group group, const std::vector<std::string> &available) {
    return layout_mappings(id, group, available, 4);
}

std::vector<Mapping> layout_mappings(const std::string &id, Group group, const std::vector<std::string> &available,
                                     int binary_bits) {
    std::vector<Mapping> out;
    if (id == "vrcft_v2") {
        add_params(out, vrcft_params(), "/v2/", group, 0);
    } else if (id == "vrcft_v2_binary") {
        add_params(out, vrcft_params(), "/v2/", group, std::clamp(binary_bits, 1, 8));
    } else if (id == "etvr") {
        add_params(out, etvr_params(), "/", group, 0);
    } else if (id == "baballonia" || id == "resonite" || id == "passthrough") {
        for (const auto &s : signal_list(available)) {
            const Group g = classify(s);
            if (group != Group::All && g != group)
                continue;
            Mapping m;
            m.expr = s;
            if (id == "resonite")
                m.address = std::string("{prefix}/") + (g == Group::Eye ? "eye/" : "face/") + s;
            else
                m.address = "{prefix}/" + s;
            out.push_back(std::move(m));
        }
    }
    return out;
}

// ---- Routes ----

std::string effective_prefix(const Route &r) {
    if (!r.prefix.empty())
        return r.prefix;
    const LayoutInfo *l = find_layout(r.layout);
    return l ? l->default_prefix : "";
}

bool validate(const Route &r, std::string *error) {
    auto fail = [&](const std::string &msg) {
        set_error(error, (r.id.empty() ? std::string("route") : "route '" + r.id + "'") + ": " + msg);
        return false;
    };
    if (r.id.empty() || r.id.size() > 32)
        return fail("the id must have 1 to 32 characters");
    for (char c : r.id)
        if (!(std::islower(static_cast<unsigned char>(c)) || std::isdigit(static_cast<unsigned char>(c)) || c == '_' ||
              c == '-'))
            return fail("the id may only use a-z, 0-9, '_' and '-'");
    if (r.label.size() > 128)
        return fail("the label is too long");
    in_addr a{};
    if (r.host != "localhost" && inet_pton(AF_INET, r.host.c_str(), &a) != 1)
        return fail("'" + r.host + "' is not an IPv4 address");
    if (r.port < 1 || r.port > 65535)
        return fail("port " + std::to_string(r.port) + " is not a UDP port");
    if (r.layout != "custom" && !find_layout(r.layout))
        return fail("unknown layout '" + r.layout + "'");
    if (!valid_prefix(r.prefix))
        return fail("the prefix '" + r.prefix + "' is not an OSC address");
    if (!std::isfinite(r.max_rate_hz) || r.max_rate_hz < 0 || r.max_rate_hz > 10000)
        return fail("max_rate_hz must be 0..10000");
    if (!std::isfinite(r.keepalive_s) || r.keepalive_s < 0 || r.keepalive_s > 3600)
        return fail("keepalive_s must be 0..3600");
    if (r.binary_bits < 1 || r.binary_bits > 8)
        return fail("binary_bits must be 1..8");
    if (r.custom.size() > 4096)
        return fail("too many custom mappings");
    for (const auto &m : r.custom) {
        std::string e;
        if (!check_mapping(m, &e))
            return fail(e);
        if (!valid_osc_address(substitute(m.address, effective_prefix(r))))
            return fail("'" + substitute(m.address, effective_prefix(r)) + "' is not a valid OSC address");
    }
    return true;
}

std::vector<Mapping> route_mappings(const Route &r, const std::vector<std::string> &available) {
    std::vector<Mapping> all;
    if (r.layout != "custom")
        all = layout_mappings(r.layout, r.group, available, r.binary_bits);
    for (const auto &m : r.custom)
        if (in_group(m, r.group))
            all.push_back(m);
    const std::string prefix = effective_prefix(r);
    std::vector<Mapping> out;
    std::map<std::string, size_t> at;
    for (auto &m : all) {
        m.address = substitute(m.address, prefix);
        auto it = at.find(m.address);
        if (it != at.end()) {
            out[it->second] = std::move(m);
        } else {
            at.emplace(m.address, out.size());
            out.push_back(std::move(m));
        }
    }
    return out;
}

json to_json(const Route &r) {
    json custom = json::array();
    for (const auto &m : r.custom)
        custom.push_back(to_json(m));
    return {{"id", r.id},
            {"label", r.label},
            {"enabled", r.enabled},
            {"host", r.host},
            {"port", r.port},
            {"group", to_string(r.group)},
            {"layout", r.layout},
            {"custom", custom},
            {"prefix", r.prefix},
            {"bundle", r.bundle},
            {"max_rate_hz", r.max_rate_hz},
            {"only_changed", r.only_changed},
            {"keepalive_s", r.keepalive_s},
            {"binary_bits", r.binary_bits}};
}

std::optional<Route> route_from_json(const json &j, std::string *error) {
    if (!j.is_object()) {
        set_error(error, "a route must be an object");
        return std::nullopt;
    }
    Route r;
    auto fail = [&](const std::string &msg) {
        set_error(error, (r.id.empty() ? std::string("route") : "route '" + r.id + "'") + ": " + msg);
        return std::nullopt;
    };
    try {
        for (auto [key, field] : {std::pair{"id", &r.id}, std::pair{"label", &r.label}, std::pair{"host", &r.host},
                                  std::pair{"layout", &r.layout}, std::pair{"prefix", &r.prefix}}) {
            if (!j.contains(key))
                continue;
            if (!j[key].is_string())
                return fail(std::string("'") + key + "' must be a string");
            *field = j[key].get<std::string>();
        }
        for (auto [key, field] : {std::pair{"enabled", &r.enabled}, std::pair{"bundle", &r.bundle},
                                  std::pair{"only_changed", &r.only_changed}}) {
            if (!j.contains(key))
                continue;
            if (!j[key].is_boolean())
                return fail(std::string("'") + key + "' must be true or false");
            *field = j[key].get<bool>();
        }
        for (auto [key, field] : {std::pair{"max_rate_hz", &r.max_rate_hz}, std::pair{"keepalive_s", &r.keepalive_s}}) {
            if (!j.contains(key))
                continue;
            if (!j[key].is_number())
                return fail(std::string("'") + key + "' must be a number");
            *field = j[key].get<double>();
        }
        for (auto [key, field] : {std::pair{"port", &r.port}, std::pair{"binary_bits", &r.binary_bits}}) {
            if (!j.contains(key))
                continue;
            if (!j[key].is_number_integer())
                return fail(std::string("'") + key + "' must be an integer");
            *field = j[key].get<int>();
        }
        if (j.contains("group")) {
            auto g = j["group"].is_string() ? group_from_string(j["group"].get<std::string>()) : std::nullopt;
            if (!g)
                return fail("'group' must be all, face or eye");
            r.group = *g;
        }
        if (j.contains("custom")) {
            if (!j["custom"].is_array())
                return fail("'custom' must be an array");
            for (const auto &mj : j["custom"]) {
                std::string e;
                auto m = mapping_from_json(mj, &e);
                if (!m)
                    return fail(e);
                r.custom.push_back(std::move(*m));
            }
        }
    } catch (const std::exception &e) {
        return fail(e.what());
    }
    if (!validate(r, error))
        return std::nullopt;
    return r;
}

std::vector<Route> default_routes() {
    std::vector<Route> out;
    auto add = [&](std::string id, std::string label, std::string layout, Group g, int port) {
        Route r;
        r.id = std::move(id);
        r.label = std::move(label);
        r.enabled = false;
        r.layout = std::move(layout);
        r.group = g;
        r.port = port;
        out.push_back(std::move(r));
    };
    add("vrchat", "VRChat avatar (VRCFT v2)", "vrcft_v2", Group::All, 9000);
    add("vrchat_binary", "VRChat avatar (VRCFT v2, binary)", "vrcft_v2_binary", Group::All, 9000);
    add("baballonia", "Baballonia / VRCFT Babble module", "baballonia", Group::All, 8888);
    add("etvr", "EyeTrackVR eye parameters", "etvr", Group::Eye, 9000);
    add("resonite_face", "Plain OSC face (in-world receivers)", "resonite", Group::Face, 9010);
    add("resonite_eye", "Plain OSC eyes (in-world receivers)", "resonite", Group::Eye, 9011);
    add("passthrough", "All signals", "passthrough", Group::All, 9100);
    return out;
}

json route_schema() {
    json layout_options = json::array(), layout_labels = json::array(), layout_defaults = json::object();
    for (const auto &l : layout_table()) {
        layout_options.push_back(l.id);
        layout_labels.push_back(l.label);
        layout_defaults[l.id] = {{"prefix", l.default_prefix}, {"port", l.default_port}, {"description", l.description}};
    }
    layout_options.push_back("custom");
    layout_labels.push_back("Custom");
    layout_defaults["custom"] = {{"prefix", ""}, {"port", 9000}, {"description", "Only the route's own mappings."}};

    json functions = json::array();
    for (const auto &f : kFuncs)
        functions.push_back({{"name", f.name}, {"min_args", f.min_args}, {"max_args", f.max_args}});

    const json mapping_fields = json::array({
        {{"key", "address"}, {"label", "Address"}, {"kind", "text"}, {"hint", "The OSC address; {prefix} is replaced."}},
        {{"key", "expr"},
         {"label", "Value"},
         {"kind", "expr"},
         {"hint", "A signal, a number, or avg/max/min/sum/sub/mul/inv/neg/abs/clamp/pos/negpart(...)."}},
        {{"key", "scale"}, {"label", "Scale"}, {"kind", "number"}, {"min", -100}, {"max", 100}, {"step", 0.01}},
        {{"key", "offset"}, {"label", "Offset"}, {"kind", "number"}, {"min", -100}, {"max", 100}, {"step", 0.01}},
        {{"key", "type"},
         {"label", "Type"},
         {"kind", "choice"},
         {"options", {"float", "bool", "int", "binary"}},
         {"labels", {"Float", "Bool (T/F)", "Int", "Binary bit"}}},
        {{"key", "bit"},
         {"label", "Bit"},
         {"kind", "number"},
         {"min", -1},
         {"max", 7},
         {"step", 1},
         {"hint", "-1 is the Negative flag."},
         {"show_if", {{"type", "binary"}}}},
        {{"key", "bits"},
         {"label", "Bits"},
         {"kind", "number"},
         {"min", 1},
         {"max", 8},
         {"step", 1},
         {"show_if", {{"type", "binary"}}}},
    });

    return json::array({
        {{"key", "id"},
         {"label", "Id"},
         {"group", "Destination"},
         {"kind", "text"},
         {"pattern", "^[a-z0-9_-]{1,32}$"},
         {"hint", "A unique name: a-z, 0-9, '_' and '-'."}},
        {{"key", "label"}, {"label", "Label"}, {"group", "Destination"}, {"kind", "text"}},
        {{"key", "enabled"}, {"label", "Enabled"}, {"group", "Destination"}, {"kind", "bool"}},
        {{"key", "host"},
         {"label", "Host"},
         {"group", "Destination"},
         {"kind", "text"},
         {"validate", "ipv4"},
         {"hint", "The IPv4 address of the receiver; 127.0.0.1 is this headset."}},
        {{"key", "port"},
         {"label", "Port"},
         {"group", "Destination"},
         {"kind", "number"},
         {"min", 1},
         {"max", 65535},
         {"step", 1},
         {"validate", "port"}},
        {{"key", "group"},
         {"label", "Signals"},
         {"group", "Signals"},
         {"kind", "choice"},
         {"options", {"all", "face", "eye"}},
         {"labels", {"Face and eyes", "Face only", "Eyes only"}},
         {"hint", "Which tracking this route sends."}},
        {{"key", "layout"},
         {"label", "Layout"},
         {"group", "Signals"},
         {"kind", "choice"},
         {"options", layout_options},
         {"labels", layout_labels},
         {"defaults", layout_defaults},
         {"hint", "The parameter names that the receiver expects."}},
        {{"key", "prefix"},
         {"label", "Prefix"},
         {"group", "Signals"},
         {"kind", "text"},
         {"hint", "Replaces {prefix} in the addresses; empty uses the layout's default."}},
        {{"key", "binary_bits"},
         {"label", "Binary Bits"},
         {"group", "Signals"},
         {"kind", "number"},
         {"min", 1},
         {"max", 8},
         {"step", 1},
         {"hint", "The bits per parameter on the avatar (Name1, Name2, Name4, ...)."},
         {"show_if", {{"layout", "vrcft_v2_binary"}}}},
        {{"key", "custom"},
         {"label", "Mappings"},
         {"group", "Signals"},
         {"kind", "mappings"},
         {"fields", mapping_fields},
         {"functions", functions},
         {"hint", "The route's own mappings; with a built-in layout they are added to it and replace the same "
                  "address."}},
        {{"key", "bundle"},
         {"label", "Bundle"},
         {"group", "Sending"},
         {"kind", "bool"},
         {"hint", "Pack the values of one update into OSC bundles."}},
        {{"key", "max_rate_hz"},
         {"label", "Max Rate"},
         {"group", "Sending"},
         {"kind", "number"},
         {"min", 0},
         {"max", 1000},
         {"step", 1},
         {"hint", "Updates per second; 0 sends every update."}},
        {{"key", "only_changed"},
         {"label", "Only Changed"},
         {"group", "Sending"},
         {"kind", "bool"},
         {"hint", "Skip values that did not change."}},
        {{"key", "keepalive_s"},
         {"label", "Keepalive"},
         {"group", "Sending"},
         {"kind", "number"},
         {"min", 0},
         {"max", 60},
         {"step", 0.1},
         {"hint", "Seconds between full resends; 0 is off."}},
    });
}

}
