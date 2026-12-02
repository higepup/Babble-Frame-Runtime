// The stateless mapping steps (1 to 7) and the combine modes.

#include "remap/remap.h"
#include "remap/remap_internal.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace babble::remap {

namespace {

constexpr float kEps = 1e-6f;

// Interpolates through (0, 0), the points and (1, 1) without copying; the points must be sorted by x and in 0..1.
float points_curve_sorted(const std::vector<std::pair<float, float>> &pts, float v) {
    float x0 = 0, y0 = 0;
    for (const auto &[x1, y1] : pts) {
        if (v <= x1)
            return x1 - x0 < kEps ? y1 : y0 + (y1 - y0) * (v - x0) / (x1 - x0);
        x0 = x1;
        y0 = y1;
    }
    return 1.0f - x0 < kEps ? 1.0f : y0 + (1.0f - y0) * (v - x0) / (1.0f - x0);
}

float points_curve(const std::vector<std::pair<float, float>> &pts, float v) {
    // The points are sorted by x on load, so the usual case needs no copy (this runs for every update).
    const bool ordered = std::is_sorted(pts.begin(), pts.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    if (ordered && (pts.empty() || (pts.front().first > 0 && pts.back().first < 1)))
        return points_curve_sorted(pts, v);
    // The UI may pass them in any order, or with points at x = 0 or 1: sort a copy.
    std::vector<std::pair<float, float>> p;
    p.reserve(pts.size() + 2);
    for (const auto &pt : pts)
        if (pt.first >= 0 && pt.first <= 1)
            p.push_back(pt);
    std::stable_sort(p.begin(), p.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    if (p.empty() || p.front().first > 0)
        p.emplace(p.begin(), 0.0f, 0.0f);
    if (p.back().first < 1)
        p.emplace_back(1.0f, 1.0f);
    if (v <= p.front().first)
        return p.front().second;
    for (size_t i = 1; i < p.size(); i++) {
        if (v <= p[i].first) {
            const auto &[x0, y0] = p[i - 1];
            const auto &[x1, y1] = p[i];
            return x1 - x0 < kEps ? y1 : y0 + (y1 - y0) * (v - x0) / (x1 - x0);
        }
    }
    return p.back().second;
}

// Applies the curve to v in 0..1. Values outside 0..1 (an unclamped input) pass through, since every curve maps 0 to 0
// and 1 to 1.
float apply_curve(const ParamMap &p, float v) {
    if (v < 0 || v > 1 || p.curve == Curve::Linear)
        return v;
    const float a = p.curve_amount;
    switch (p.curve) {
    case Curve::Linear:
        return v;
    case Curve::Gamma:
        return std::pow(v, std::max(a, 0.01f));
    case Curve::SmoothStep:
        return v * v * (3 - 2 * v);
    case Curve::EaseIn:
        return 1 - std::cos(v * std::numbers::pi_v<float> / 2);
    case Curve::EaseOut:
        return std::sin(v * std::numbers::pi_v<float> / 2);
    case Curve::Sigmoid: {
        if (a < 1e-3f)
            return v;
        const auto s = [&](float x) { return 1.0f / (1.0f + std::exp(-a * (x - 0.5f))); };
        const float s0 = s(0), s1 = s(1);
        return (s(v) - s0) / (s1 - s0);
    }
    case Curve::Expo:
        if (std::fabs(a) < 1e-4f)
            return v;
        return std::expm1(a * v) / std::expm1(a);
    case Curve::Points:
        return points_curve(p.points, v);
    }
    return v;
}

}

float combine(Combine c, float a, float b) { return combine(c, a, b, 0.5f); }

float combine(Combine c, float a, float b, float weight) {
    switch (c) {
    case Combine::None:
        return a;
    case Combine::Max:
        return std::max(a, b);
    case Combine::Min:
        return std::min(a, b);
    case Combine::Average:
        return a + (b - a) * weight;
    case Combine::Add:
        return a + b;
    case Combine::Subtract:
        return a - b;
    case Combine::Multiply:
        return a * b;
    }
    return a;
}

namespace detail {

float shape_range(const ParamMap &p, float in_min, float in_max, float source_value, Trace *trace) {
    Trace t;
    t.source = source_value;
    const auto done = [&](float v) {
        if (trace) {
            *trace = t;
            trace->smoothed = trace->final = v;
        }
        return v;
    };
    if (p.mute) {
        t.normalized = t.deadzoned = t.curved = t.gained = t.output = p.mute_value;
        return done(p.mute_value);
    }
    if (!p.enabled) {
        t.normalized = t.deadzoned = t.curved = t.gained = t.output = source_value;
        return done(source_value);
    }

    // 2. normalize
    const float span = in_max - in_min;
    float v;
    if (p.use_center) {
        // Each side of the centre has its own span: in_min -> 0, in_center -> 0.5, in_max -> 1.
        const float c = p.in_center;
        const bool upper = (source_value - c) * (in_max - c) >= 0;
        const float side = upper ? in_max - c : c - in_min;
        const float d = upper ? source_value - c : c - source_value;
        v = std::fabs(side) < kEps ? 0.5f : 0.5f + (upper ? 0.5f : -0.5f) * d / side;
    } else {
        v = std::fabs(span) < kEps ? (source_value >= in_max ? 1.0f : 0.0f) : (source_value - in_min) / span;
    }
    if (p.clamp_input)
        v = std::clamp(v, 0.0f, 1.0f);
    t.normalized = v;

    // 3. deadzone and ceiling. They only cut when set, so an unclamped input keeps its range by default.
    if (p.ceiling - p.deadzone < kEps) {
        v = v > p.deadzone ? 1.0f : 0.0f;
    } else {
        if (p.deadzone > 0 && v <= p.deadzone)
            v = 0;
        else if (p.ceiling < 1 && v >= p.ceiling)
            v = 1;
        else
            v = (v - p.deadzone) / (p.ceiling - p.deadzone);
    }
    if (p.center_deadzone > 0) {
        const float cdz = std::min(p.center_deadzone, 0.49f);
        const float d = v - 0.5f;
        v = std::fabs(d) <= cdz ? 0.5f : 0.5f + std::copysign((std::fabs(d) - cdz) / (0.5f - cdz) * 0.5f, d);
    }
    t.deadzoned = v;

    // 4. invert and 5. curve
    if (p.invert)
        v = 1 - v;
    v = apply_curve(p, v);
    t.curved = v;

    // 6. gain
    v = v * p.gain + p.offset;
    t.gained = v;

    // 7. output
    v = p.out_min + v * (p.out_max - p.out_min);
    if (p.mix < 1)
        v = source_value + (v - source_value) * p.mix;
    if (p.clamp_output)
        v = std::clamp(v, std::min(p.out_min, p.out_max), std::max(p.out_min, p.out_max));
    t.output = v;
    return done(v);
}

}

float shape(const ParamMap &p, float source_value, Trace *trace) {
    return detail::shape_range(p, p.in_min, p.in_max, source_value, trace);
}

}
