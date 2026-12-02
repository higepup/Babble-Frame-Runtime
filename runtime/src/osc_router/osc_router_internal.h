#pragma once

// Parts of the OSC router that its source files share. Not for other modules.

#include "osc_router/osc_router.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace babble::oscr {

enum class Op : uint8_t { Const, Signal, Avg, Max, Min, Sum, Sub, Mul, Inv, Neg, Abs, Clamp, Pos, NegPart };

struct Expr {
    Op op = Op::Const;
    float value = 0;          // Const.
    std::string name;         // Signal.
    int index = -1;           // Signal: an index that the caller resolved, or -1.
    std::vector<Expr> args;
};

// Evaluates `e`, where leaf(const Expr &) returns the value of a Signal node or nullopt.
template <class Leaf> std::optional<float> eval_with(const Expr &e, const Leaf &leaf) {
    switch (e.op) {
    case Op::Const:
        return e.value;
    case Op::Signal:
        return leaf(e);
    default:
        break;
    }
    float a[3] = {0, 0, 0};
    float acc = 0;
    for (size_t i = 0; i < e.args.size(); i++) {
        const std::optional<float> v = eval_with(e.args[i], leaf);
        if (!v)
            return std::nullopt;
        switch (e.op) {
        case Op::Avg:
        case Op::Sum:
            acc += *v;
            break;
        case Op::Max:
            acc = i ? std::max(acc, *v) : *v;
            break;
        case Op::Min:
            acc = i ? std::min(acc, *v) : *v;
            break;
        default:
            if (i < 3)
                a[i] = *v;
            break;
        }
    }
    switch (e.op) {
    case Op::Avg:
        return e.args.empty() ? 0.0f : acc / float(e.args.size());
    case Op::Sum:
    case Op::Max:
    case Op::Min:
        return acc;
    case Op::Sub:
        return a[0] - a[1];
    case Op::Mul:
        return a[0] * a[1];
    case Op::Inv:
        return 1.0f - a[0];
    case Op::Neg:
        return -a[0];
    case Op::Abs:
        return std::fabs(a[0]);
    case Op::Clamp:
        return std::min(std::max(a[0], a[1]), a[2]);
    case Op::Pos:
        return std::max(a[0], 0.0f);
    case Op::NegPart:
        return std::max(-a[0], 0.0f);
    default:
        return std::nullopt;
    }
}

// Calls fn(Expr &) for every Signal node.
template <class Fn> void for_each_signal(Expr &e, const Fn &fn) {
    if (e.op == Op::Signal)
        fn(e);
    for (auto &a : e.args)
        for_each_signal(a, fn);
}

// One OSC value on the wire.
struct Wire {
    char tag = 'f';   // 'f', 'i', 'T' or 'F'.
    float f = 0;
    int32_t i = 0;
    bool operator==(const Wire &) const = default;
    float as_float() const { return tag == 'f' ? f : tag == 'i' ? float(i) : tag == 'T' ? 1.0f : 0.0f; }
};
// Converts a mapped value (after scale and offset) to what the mapping sends.
Wire to_wire(const Mapping &m, float v);
// Encodes one OSC message with one argument and returns the size, or 0 if it does not fit in `cap`.
size_t encode(std::string_view address, const Wire &w, uint8_t *out, size_t cap);

// One decoded OSC message for the monitor.
struct Decoded {
    std::string address;
    std::string text;   // The arguments as text, separated by spaces.
    float value = 0;    // The first numeric argument (T = 1, F = 0), or 0.
};
// Decodes a datagram (a message or a bundle, nested up to a few levels). Returns false if it is malformed.
bool decode(const uint8_t *data, size_t size, std::vector<Decoded> &out);

std::string format_value(float v);

}
