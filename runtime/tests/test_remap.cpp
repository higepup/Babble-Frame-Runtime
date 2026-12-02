#include <doctest/doctest.h>

#include "core/threading.h"
#include "remap/remap.h"
#include "state/expression_state.h"

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <set>
#include <thread>

using namespace babble;
using namespace babble::remap;
using json = nlohmann::json;
using doctest::Approx;

namespace {

ParamMap pm(const std::string &target) { return default_for(target); }

// A raw snapshot with the given names and values (confidence 1, t_ns as given).
ExpressionState::Snapshot snap(const std::vector<std::pair<std::string, float>> &values, uint64_t t_ns = 1) {
    ExpressionState::Snapshot s;
    for (const auto &[n, v] : values) {
        s.names.push_back(n);
        s.signals.push_back(Signal{v, 1.0f, t_ns});
    }
    return s;
}

const Engine::Output *output_of(const std::vector<Engine::Output> &out, const std::string &name) {
    for (const auto &o : out)
        if (o.name == name)
            return &o;
    return nullptr;
}

// Runs one engine step and returns the value of `name` (NAN if it is missing).
float step(Engine &e, const std::vector<std::pair<std::string, float>> &values, uint64_t t_ns) {
    std::vector<Engine::Output> out;
    e.process(snap(values, t_ns), t_ns, out);
    const auto *o = output_of(out, values.front().first);
    return o ? o->mapped.value : NAN;
}

Engine engine_with(const ParamMap &p) {
    Engine e;
    Profile prof;
    prof.params.push_back(p);
    e.set_profile(prof);
    return e;
}

constexpr uint64_t kMs = 1'000'000;

}

TEST_CASE("remap enum names round trip and the signed signals are the gaze axes") {
    for (Curve c : {Curve::Linear, Curve::Gamma, Curve::SmoothStep, Curve::EaseIn, Curve::EaseOut, Curve::Sigmoid,
                    Curve::Expo, Curve::Points})
        CHECK(curve_from_string(to_string(c)) == c);
    for (Combine c : {Combine::None, Combine::Max, Combine::Min, Combine::Average, Combine::Add, Combine::Subtract,
                      Combine::Multiply})
        CHECK(combine_from_string(to_string(c)) == c);
    for (Smoothing s : {Smoothing::None, Smoothing::Ema, Smoothing::OneEuro})
        CHECK(smoothing_from_string(to_string(s)) == s);
    CHECK(curve_from_string("SmoothStep") == Curve::SmoothStep);
    CHECK_FALSE(curve_from_string("wobbly"));
    CHECK_FALSE(combine_from_string(""));
    CHECK_FALSE(smoothing_from_string("kalman"));

    CHECK(is_signed_signal("LeftEyeX"));
    CHECK(is_signed_signal("RightEyeY"));
    CHECK_FALSE(is_signed_signal("LeftEyeLid"));
    CHECK_FALSE(is_signed_signal("jawOpen"));
    CHECK(default_for("LeftEyeX").in_min == -1);
    CHECK(default_for("LeftEyeX").out_min == -1);
    CHECK(default_for("jawOpen").in_min == 0);
    CHECK(default_for("jawOpen").target == "jawOpen");
}

TEST_CASE("remap curves hit their endpoints and expected midpoints") {
    ParamMap p = pm("jawOpen");
    const auto at = [&](Curve c, float amount, float v) {
        p.curve = c;
        p.curve_amount = amount;
        return shape(p, v);
    };
    for (Curve c : {Curve::Linear, Curve::Gamma, Curve::SmoothStep, Curve::EaseIn, Curve::EaseOut, Curve::Sigmoid,
                    Curve::Expo, Curve::Points}) {
        CAPTURE(to_string(c));
        CHECK(at(c, 2, 0) == Approx(0));
        CHECK(at(c, 2, 1) == Approx(1));
    }
    CHECK(at(Curve::Linear, 1, 0.3f) == Approx(0.3f));
    CHECK(at(Curve::Gamma, 2, 0.5f) == Approx(0.25f));
    CHECK(at(Curve::Gamma, 0.5f, 0.25f) == Approx(0.5f));
    CHECK(at(Curve::SmoothStep, 1, 0.5f) == Approx(0.5f));
    CHECK(at(Curve::SmoothStep, 1, 0.25f) == Approx(0.15625f));
    CHECK(at(Curve::EaseIn, 1, 0.5f) == Approx(1 - std::cos(std::numbers::pi / 4)));
    CHECK(at(Curve::EaseOut, 1, 0.5f) == Approx(std::sin(std::numbers::pi / 4)));
    CHECK(at(Curve::Sigmoid, 10, 0.5f) == Approx(0.5f));
    CHECK(at(Curve::Sigmoid, 10, 0.25f) < 0.25f);
    CHECK(at(Curve::Sigmoid, 0, 0.3f) == Approx(0.3f));   // Steepness 0 is linear.
    CHECK(at(Curve::Expo, 0, 0.4f) == Approx(0.4f));
    CHECK(at(Curve::Expo, 3, 0.5f) == Approx(std::expm1(1.5) / std::expm1(3.0)));
    CHECK(at(Curve::Expo, -3, 0.5f) > 0.5f);

    p.points = {{0.5f, 0.8f}};
    CHECK(at(Curve::Points, 0, 0.5f) == Approx(0.8f));
    CHECK(at(Curve::Points, 0, 0.25f) == Approx(0.4f));
    CHECK(at(Curve::Points, 0, 0.75f) == Approx(0.9f));
    // An explicit point at x = 0 replaces the implied (0, 0).
    p.points = {{0, 0.2f}, {1, 0.6f}};
    CHECK(at(Curve::Points, 0, 0) == Approx(0.2f));
    CHECK(at(Curve::Points, 0, 0.5f) == Approx(0.4f));
    CHECK(at(Curve::Points, 0, 1) == Approx(0.6f));
}

TEST_CASE("remap shape normalizes, applies deadzones, invert, gain and the output range") {
    ParamMap p = pm("jawOpen");
    CHECK(shape(p, 0.42f) == Approx(0.42f));   // The defaults are the identity.

    p.in_min = 0.2f;
    p.in_max = 0.6f;
    CHECK(shape(p, 0.4f) == Approx(0.5f));
    CHECK(shape(p, 0.1f) == Approx(0));        // Clamped input.
    CHECK(shape(p, 0.9f) == Approx(1));
    p.clamp_input = false;
    p.clamp_output = false;
    CHECK(shape(p, 0.8f) == Approx(1.5f));
    p.clamp_input = true;
    p.clamp_output = true;
    // A reversed input range flips the direction.
    p.in_min = 1;
    p.in_max = 0;
    CHECK(shape(p, 0.25f) == Approx(0.75f));
    // An empty input range is a step.
    p.in_min = p.in_max = 0.5f;
    CHECK(shape(p, 0.4f) == Approx(0));
    CHECK(shape(p, 0.6f) == Approx(1));

    p = pm("jawOpen");
    p.deadzone = 0.2f;
    p.ceiling = 0.8f;
    CHECK(shape(p, 0.1f) == Approx(0));
    CHECK(shape(p, 0.2f) == Approx(0));
    CHECK(shape(p, 0.5f) == Approx(0.5f));
    CHECK(shape(p, 0.35f) == Approx(0.25f));
    CHECK(shape(p, 0.9f) == Approx(1));

    p = pm("jawOpen");
    p.invert = true;
    CHECK(shape(p, 0.2f) == Approx(0.8f));

    p = pm("jawOpen");
    p.gain = 2;
    CHECK(shape(p, 0.3f) == Approx(0.6f));
    CHECK(shape(p, 0.7f) == Approx(1));        // Clamped output.
    p.offset = -0.1f;
    CHECK(shape(p, 0.3f) == Approx(0.5f));
    CHECK(shape(p, 0.01f) == Approx(0));

    p = pm("jawOpen");
    p.out_min = 0.2f;
    p.out_max = 0.6f;
    CHECK(shape(p, 0.5f) == Approx(0.4f));
    p.gain = 3;
    CHECK(shape(p, 0.5f) == Approx(0.6f));
    p.clamp_output = false;
    CHECK(shape(p, 0.5f) == Approx(0.8f));

    // The trace records each step.
    p = pm("jawOpen");
    p.in_max = 0.5f;
    p.invert = true;
    p.curve = Curve::Gamma;
    p.curve_amount = 2;
    p.gain = 0.5f;
    p.out_max = 2;
    p.clamp_output = false;
    Trace t;
    const float v = shape(p, 0.25f, &t);
    CHECK(t.source == Approx(0.25f));
    CHECK(t.normalized == Approx(0.5f));
    CHECK(t.deadzoned == Approx(0.5f));
    CHECK(t.curved == Approx(0.25f));
    CHECK(t.gained == Approx(0.125f));
    CHECK(t.output == Approx(0.25f));
    CHECK(t.final == Approx(v));

    // Mute and disabled.
    p = pm("jawOpen");
    p.gain = 2;
    p.enabled = false;
    CHECK(shape(p, 0.3f) == Approx(0.3f));
    p.mute = true;
    p.mute_value = 0.7f;
    CHECK(shape(p, 0.3f) == Approx(0.7f));
}

TEST_CASE("remap shape handles signed signals, the center deadzone, mix and an unclamped input") {
    ParamMap p = pm("LeftEyeX");
    CHECK(shape(p, -1) == Approx(-1));
    CHECK(shape(p, 0) == Approx(0));
    CHECK(shape(p, 0.5f) == Approx(0.5f));
    CHECK(shape(p, 1) == Approx(1));
    p.invert = true;
    CHECK(shape(p, 0.5f) == Approx(-0.5f));
    p.invert = false;
    p.gain = 0.5f;
    CHECK(shape(p, 1) == Approx(0));   // Gain works on the normalized value, so it pulls toward -1.

    p = pm("LeftEyeX");
    p.center_deadzone = 0.1f;   // 0.1 normalized = 0.2 in -1..1.
    CHECK(shape(p, 0.15f) == Approx(0));
    CHECK(shape(p, -0.15f) == Approx(0));
    CHECK(shape(p, 1) == Approx(1));
    CHECK(shape(p, -1) == Approx(-1));
    CHECK(shape(p, 0.6f) == Approx(0.5f));

    p = pm("jawOpen");
    p.gain = 2;
    p.mix = 0.5f;
    CHECK(shape(p, 0.2f) == Approx(0.3f));   // Halfway between 0.2 and 0.4.
    p.mix = 0;
    CHECK(shape(p, 0.2f) == Approx(0.2f));

    // Without clamping, values outside 0..1 keep going and skip the curve.
    p = pm("jawOpen");
    p.clamp_input = false;
    p.clamp_output = false;
    p.curve = Curve::Gamma;
    p.curve_amount = 2;
    CHECK(shape(p, 1.5f) == Approx(1.5f));
    CHECK(shape(p, -0.5f) == Approx(-0.5f));
}

TEST_CASE("remap combine modes") {
    CHECK(combine(Combine::None, 0.2f, 0.8f) == Approx(0.2f));
    CHECK(combine(Combine::Max, 0.2f, 0.8f) == Approx(0.8f));
    CHECK(combine(Combine::Min, 0.2f, 0.8f) == Approx(0.2f));
    CHECK(combine(Combine::Average, 0.2f, 0.8f) == Approx(0.5f));
    CHECK(combine(Combine::Add, 0.2f, 0.8f) == Approx(1.0f));
    CHECK(combine(Combine::Subtract, 0.2f, 0.8f) == Approx(-0.6f));
    CHECK(combine(Combine::Multiply, 0.5f, 0.8f) == Approx(0.4f));
    CHECK(combine(Combine::Average, 0.2f, 0.8f, 0.25f) == Approx(0.35f));
    CHECK(combine(Combine::Average, 0.2f, 0.8f, 0) == Approx(0.2f));

    // In the engine: a mapped raw signal combined with a second source.
    ParamMap p = pm("LeftEyeLid");
    p.combines = {CombineStep{Combine::Average, "RightEyeLid", 1.0f, 0.25f}};
    Engine e = engine_with(p);
    std::vector<Engine::Output> out;
    e.process(snap({{"LeftEyeLid", 0.2f}, {"RightEyeLid", 1.0f}}), 0, out);
    REQUIRE(output_of(out, "LeftEyeLid"));
    CHECK(output_of(out, "LeftEyeLid")->raw.value == Approx(0.4f));
    CHECK(output_of(out, "LeftEyeLid")->mapped.value == Approx(0.4f));
    CHECK(output_of(out, "RightEyeLid")->mapped.value == Approx(1.0f));
}

TEST_CASE("remap engine passes through, hides, and makes virtual outputs") {
    Profile prof;
    ParamMap jaw = pm("jawOpen");
    jaw.gain = 2;
    prof.params.push_back(jaw);
    ParamMap virt = pm("mouthOpenMax");
    virt.source = "jawOpen";
    virt.combines = {CombineStep{Combine::Max, "mouthFunnel"}};
    prof.params.push_back(virt);
    ParamMap missing = pm("ghost");
    missing.source = "notASignal";
    prof.params.push_back(missing);
    ParamMap internal = pm("_frame");   // Internal targets are ignored.
    internal.gain = 0;
    prof.params.push_back(internal);
    prof.hidden = {"tongueOut"};

    Engine e;
    e.set_profile(prof);
    CHECK(e.profile().params.size() == 3);
    std::vector<Engine::Output> out;
    e.process(snap({{"jawOpen", 0.3f}, {"mouthFunnel", 0.5f}, {"tongueOut", 0.9f}, {"_frame", 42}}), 0, out);

    REQUIRE(out.size() == 4);
    CHECK(out[0].name == "jawOpen");
    CHECK(out[0].has_map);
    CHECK(out[0].mapped.value == Approx(0.6f));
    CHECK(out[0].raw.value == Approx(0.3f));
    CHECK(out[1].name == "mouthFunnel");
    CHECK_FALSE(out[1].has_map);
    CHECK(out[1].mapped.value == Approx(0.5f));
    CHECK(out[2].name == "_frame");
    CHECK(out[2].mapped.value == 42);   // Internal signals pass through unclamped.
    CHECK(out[3].name == "mouthOpenMax");
    CHECK(out[3].has_map);
    CHECK(out[3].mapped.value == Approx(0.5f));
    CHECK_FALSE(output_of(out, "tongueOut"));
    CHECK_FALSE(output_of(out, "ghost"));

    // The mapped values keep the source confidence and timestamp.
    auto s = snap({{"jawOpen", 0.3f}}, 777);
    s.signals[0].confidence = 0.6f;
    e.process(s, 0, out);
    CHECK(output_of(out, "jawOpen")->mapped.t_ns == 777);
    CHECK(output_of(out, "jawOpen")->mapped.confidence == Approx(0.6f));

    // Bypass passes every raw signal through unchanged.
    prof.bypass = true;
    e.set_profile(prof);
    e.process(snap({{"jawOpen", 0.3f}, {"tongueOut", 0.9f}}), 0, out);
    REQUIRE(out.size() == 2);
    CHECK(out[0].mapped.value == Approx(0.3f));
    CHECK_FALSE(out[0].has_map);
    CHECK(out[1].name == "tongueOut");
}

TEST_CASE("remap EMA and One Euro smoothing converge") {
    ParamMap p = pm("jawOpen");
    p.smoothing = Smoothing::Ema;
    p.ema_alpha = 0.5f;
    Engine e = engine_with(p);
    CHECK(step(e, {{"jawOpen", 0}}, 1 * kMs) == Approx(0));
    CHECK(step(e, {{"jawOpen", 1}}, 2 * kMs) == Approx(0.5f));
    CHECK(step(e, {{"jawOpen", 1}}, 3 * kMs) == Approx(0.75f));
    float v = 0;
    for (int i = 4; i < 40; i++)
        v = step(e, {{"jawOpen", 1}}, i * kMs);
    CHECK(v == Approx(1).epsilon(1e-4));

    // A repeated sample (same t_ns) does not advance the filter.
    CHECK(step(e, {{"jawOpen", 0}}, 39 * kMs) == Approx(v));

    // Asymmetric: falls slower than it rises.
    p.ema_alpha = 1;
    p.ema_alpha_fall = 0.25f;
    e = engine_with(p);
    step(e, {{"jawOpen", 1}}, 1 * kMs);
    CHECK(step(e, {{"jawOpen", 0}}, 2 * kMs) == Approx(0.75f));
    CHECK(step(e, {{"jawOpen", 1}}, 3 * kMs) == Approx(1));

    p = pm("jawOpen");
    p.smoothing = Smoothing::OneEuro;
    p.one_euro = OneEuroParams{1.0, 0.0, 1.0};
    e = engine_with(p);
    CHECK(step(e, {{"jawOpen", 0}}, 10 * kMs) == Approx(0));
    const float first = step(e, {{"jawOpen", 1}}, 20 * kMs);
    CHECK(first > 0);
    CHECK(first < 0.5f);
    for (int i = 3; i < 400; i++)
        v = step(e, {{"jawOpen", 1}}, uint64_t(i) * 10 * kMs);
    CHECK(v == Approx(1).epsilon(1e-3));

    e.reset_filters();
    CHECK(step(e, {{"jawOpen", 0.2f}}, 5000 * kMs) == Approx(0.2f));   // Starts fresh from the next sample.
}

TEST_CASE("remap rate limit, hysteresis, snap and confidence gate") {
    ParamMap p = pm("jawOpen");
    p.max_speed = 2;   // 2 units per second = 0.02 per 10 ms.
    Engine e = engine_with(p);
    CHECK(step(e, {{"jawOpen", 0}}, 10 * kMs) == Approx(0));
    CHECK(step(e, {{"jawOpen", 1}}, 20 * kMs) == Approx(0.02f));
    CHECK(step(e, {{"jawOpen", 1}}, 30 * kMs) == Approx(0.04f));
    CHECK(step(e, {{"jawOpen", 0}}, 40 * kMs) == Approx(0.02f));

    p.max_speed_fall = 4;
    e = engine_with(p);
    step(e, {{"jawOpen", 0.5f}}, 10 * kMs);
    CHECK(step(e, {{"jawOpen", 1}}, 20 * kMs) == Approx(0.52f));
    CHECK(step(e, {{"jawOpen", 0}}, 30 * kMs) == Approx(0.48f));

    // Only the falling limit.
    p.max_speed = 0;
    e = engine_with(p);
    step(e, {{"jawOpen", 0}}, 10 * kMs);
    CHECK(step(e, {{"jawOpen", 1}}, 20 * kMs) == Approx(1));
    CHECK(step(e, {{"jawOpen", 0}}, 30 * kMs) == Approx(0.96f));

    p = pm("jawOpen");
    p.hysteresis = 0.05f;
    e = engine_with(p);
    step(e, {{"jawOpen", 0.5f}}, 10 * kMs);
    CHECK(step(e, {{"jawOpen", 0.53f}}, 20 * kMs) == Approx(0.5f));
    CHECK(step(e, {{"jawOpen", 0.47f}}, 30 * kMs) == Approx(0.5f));
    CHECK(step(e, {{"jawOpen", 0.6f}}, 40 * kMs) == Approx(0.6f));

    p = pm("jawOpen");
    p.snap = 0.05f;
    e = engine_with(p);
    CHECK(step(e, {{"jawOpen", 0.03f}}, 10 * kMs) == Approx(0));
    CHECK(step(e, {{"jawOpen", 0.97f}}, 20 * kMs) == Approx(1));
    CHECK(step(e, {{"jawOpen", 0.5f}}, 30 * kMs) == Approx(0.5f));

    p = pm("jawOpen");
    p.min_confidence = 0.5f;
    e = engine_with(p);
    step(e, {{"jawOpen", 0.4f}}, 10 * kMs);
    auto s = snap({{"jawOpen", 0.9f}}, 20 * kMs);
    s.signals[0].confidence = 0.1f;
    std::vector<Engine::Output> out;
    e.process(s, 20 * kMs, out);
    CHECK(out[0].mapped.value == Approx(0.4f));
    CHECK(out[0].trace.output == Approx(0.9f));   // The trace still shows what the value would be.
    CHECK(step(e, {{"jawOpen", 0.9f}}, 30 * kMs) == Approx(0.9f));
}

TEST_CASE("remap calibration records the source range and applies it") {
    Profile prof;
    ParamMap jaw = pm("jawOpen");
    jaw.gain = 1;
    prof.params.push_back(jaw);
    ParamMap rev = pm("mouthClose");
    rev.in_min = 1;
    rev.in_max = 0;
    prof.params.push_back(rev);
    Engine e;
    e.set_profile(prof);

    e.calibrate_begin({});
    CHECK(e.calibrating());
    std::vector<Engine::Output> out;
    uint64_t t = 0;
    for (float v : {0.3f, 0.1f, 0.7f, 0.5f})
        e.process(snap({{"jawOpen", v}, {"mouthClose", v / 2}, {"tongueOut", v}}, ++t), 0, out);
    auto cal = e.calibration();
    REQUIRE(cal.size() == 2);
    CHECK(cal[0].target == "jawOpen");
    CHECK(cal[0].min == Approx(0.1f));
    CHECK(cal[0].max == Approx(0.7f));
    CHECK(cal[0].samples == 4);

    auto res = e.calibrate_end(true);
    CHECK(res.size() == 2);
    CHECK_FALSE(e.calibrating());
    CHECK(e.profile().params[0].in_min == Approx(0.1f));
    CHECK(e.profile().params[0].in_max == Approx(0.7f));
    CHECK(e.profile().params[1].in_min == Approx(0.35f));   // The reversed range stays reversed.
    CHECK(e.profile().params[1].in_max == Approx(0.05f));
    CHECK(step(e, {{"jawOpen", 0.4f}}, 100) == Approx(0.5f));

    // A named target without a map gets one, and a flat range is not applied.
    e.calibrate_begin({"tongueOut", "jawForward"});
    for (float v : {0.2f, 0.6f})
        e.process(snap({{"tongueOut", v}, {"jawForward", 0.3f}}, ++t), 0, out);
    e.calibrate_end(true);
    REQUIRE(e.profile().params.size() == 3);
    CHECK(e.profile().params[2].target == "tongueOut");
    CHECK(e.profile().params[2].in_max == Approx(0.6f));

    // Without apply nothing changes.
    const Profile before = e.profile();
    e.calibrate_begin({});
    e.process(snap({{"jawOpen", 0.9f}, {"jawOpen", 0.0f}}, ++t), 0, out);
    e.calibrate_end(false);
    CHECK(e.profile() == before);
}

TEST_CASE("remap auto calibration widens the input range") {
    ParamMap p = pm("jawOpen");
    p.auto_calibrate = true;
    Engine e = engine_with(p);
    CHECK(step(e, {{"jawOpen", 0.3f}}, 1) == Approx(0.3f));   // Too narrow a range uses in_min / in_max.
    CHECK(step(e, {{"jawOpen", 0.5f}}, 2) == Approx(1));
    CHECK(step(e, {{"jawOpen", 0.4f}}, 3) == Approx(0.5f));
    CHECK(step(e, {{"jawOpen", 0.1f}}, 4) == Approx(0));
    CHECK(step(e, {{"jawOpen", 0.3f}}, 5) == Approx(0.5f));
}

TEST_CASE("remap ParamMap and Profile JSON round trip") {
    ParamMap p = pm("RightEyeX");
    p.source = "LeftEyeX";
    p.combines = {CombineStep{Combine::Average, "RightEyeX", 1.0f, 0.3f},
                  CombineStep{Combine::Subtract, "LeftEyeY", -0.5f, 0.5f}};
    p.use_center = true;
    p.in_center = 0.1f;
    p.enabled = false;
    p.mute = true;
    p.mute_value = -0.5f;
    p.in_min = -0.8f;
    p.in_max = 0.9f;
    p.clamp_input = false;
    p.auto_calibrate = true;
    p.min_confidence = 0.2f;
    p.deadzone = 0.1f;
    p.ceiling = 0.95f;
    p.center_deadzone = 0.05f;
    p.invert = true;
    p.curve = Curve::Points;
    p.curve_amount = 2.5f;
    p.points = {{0.25f, 0.1f}, {0.75f, 0.9f}};
    p.gain = 1.5f;
    p.offset = 0.1f;
    p.out_min = -0.7f;
    p.out_max = 0.7f;
    p.clamp_output = false;
    p.mix = 0.8f;
    p.snap = 0.02f;
    p.smoothing = Smoothing::OneEuro;
    p.ema_alpha = 0.3f;
    p.ema_alpha_fall = 0.1f;
    p.one_euro = OneEuroParams{0.7, 2.0, 1.5};
    p.hysteresis = 0.01f;
    p.max_speed = 3;
    p.max_speed_fall = 6;

    std::string err;
    auto back = param_from_json(to_json(p), &err);
    REQUIRE_MESSAGE(back, err);
    CHECK(*back == p);
    // Through text as well.
    back = param_from_json(json::parse(to_json(p).dump()), &err);
    REQUIRE(back);
    CHECK(*back == p);

    // Missing keys keep the defaults of the target.
    back = param_from_json(json{{"target", "LeftEyeY"}, {"gain", 2}});
    REQUIRE(back);
    ParamMap expect = default_for("LeftEyeY");
    expect.gain = 2;
    CHECK(*back == expect);

    // Points are sorted by x.
    back = param_from_json(json{{"target", "jawOpen"}, {"points", {{0.8, 0.1}, {0.2, 0.3}}}});
    REQUIRE(back);
    CHECK(back->points[0].first == Approx(0.2f));

    Profile prof;
    prof.name = "test";
    prof.bypass = true;
    prof.params = {p, pm("jawOpen")};
    prof.hidden = {"tongueOut", "cheekPuffLeft"};
    auto pb = profile_from_json(to_json(prof), &err);
    REQUIRE_MESSAGE(pb, err);
    CHECK(*pb == prof);
    CHECK(profile_from_json(json::object())->name == "default");

    // The object form of params is keyed by target.
    json by_target = json::object();
    by_target["jawOpen"] = json{{"gain", 3}};
    pb = profile_from_json(json{{"params", by_target}}, &err);
    REQUIRE_MESSAGE(pb, err);
    REQUIRE(pb->params.size() == 1);
    CHECK(pb->params[0].target == "jawOpen");
    CHECK(pb->params[0].gain == 3);
}

TEST_CASE("remap JSON rejects bad values") {
    const auto bad = [](json j) {
        std::string err;
        const bool ok = param_from_json(j, &err).has_value();
        CAPTURE(j.dump());
        CHECK_FALSE(ok);
        CHECK_FALSE(err.empty());
        return err;
    };
    bad(json::array());
    bad(json{{"gain", 1}});
    bad(json{{"target", ""}});
    bad(json{{"target", 5}});
    bad(json{{"target", "_frame"}});
    CHECK(bad(json{{"target", "jawOpen"}, {"gain", "high"}}).find("gain") != std::string::npos);
    bad(json{{"target", "jawOpen"}, {"invert", 1}});
    bad(json{{"target", "jawOpen"}, {"source", 3}});
    CHECK(bad(json{{"target", "jawOpen"}, {"curve", "wobbly"}}).find("curve") != std::string::npos);
    bad(json{{"target", "jawOpen"}, {"combine", "xor"}});
    bad(json{{"target", "jawOpen"}, {"combines", 3}});
    bad(json{{"target", "jawOpen"}, {"combines", {{{"op", "xor"}, {"source", "a"}}}}});
    CHECK(bad(json{{"target", "jawOpen"}, {"combines", {{{"op", "max"}}}}}).find("combines[0].source") !=
          std::string::npos);
    bad(json{{"target", "jawOpen"}, {"combines", {{{"op", "none"}, {"source", "a"}}}}});
    bad(json{{"target", "jawOpen"}, {"combines", {{{"op", "average"}, {"source", "a"}, {"weight", 2}}}}});
    bad(json{{"target", "jawOpen"}, {"combines", {{{"op", "add"}, {"source", "a"}, {"scale", 50}}}}});
    {
        json many = json::array();
        for (int i = 0; i < 9; i++)
            many.push_back({{"op", "max"}, {"source", "a"}});
        bad(json{{"target", "jawOpen"}, {"combines", many}});
    }
    CHECK_FALSE(profile_from_json(json{{"eye_link", {{"lid", "glue"}}}}));
    CHECK_FALSE(profile_from_json(json{{"eye_link", {{"vergence_max", 3}}}}));
    CHECK_FALSE(profile_from_json(json{{"eye_link", 1}}));
    bad(json{{"target", "jawOpen"}, {"smoothing", 1}});
    bad(json{{"target", "jawOpen"}, {"ema_alpha", 1.5}});
    bad(json{{"target", "jawOpen"}, {"deadzone", -0.1}});
    bad(json{{"target", "jawOpen"}, {"max_speed", -1}});
    bad(json{{"target", "jawOpen"}, {"mix", 2}});
    bad(json{{"target", "jawOpen"}, {"snap", 0.9}});
    bad(json{{"target", "jawOpen"}, {"center_deadzone", 0.5}});
    bad(json{{"target", "jawOpen"}, {"points", json::array({json::array({0.5})})}});
    bad(json{{"target", "jawOpen"}, {"points", json::array({json::array({1.5, 0.5})})}});
    bad(json{{"target", "jawOpen"}, {"points", 3}});
    CHECK(bad(json{{"target", "jawOpen"}, {"one_euro", {{"beta", "x"}}}}).find("one_euro.beta") !=
          std::string::npos);
    bad(json{{"target", "jawOpen"}, {"one_euro", {{"min_cutoff", 0}}}});
    bad(json{{"target", "jawOpen"}, {"one_euro", 1}});

    std::string err;
    CHECK_FALSE(profile_from_json(json{{"params", {{{"target", "jawOpen"}, {"gain", "x"}}}}}, &err));
    CHECK(err.find("params[0]") != std::string::npos);
    CHECK_FALSE(profile_from_json(json{{"params", {{{"target", "a"}}, {{"target", "a"}}}}}, &err));
    CHECK_FALSE(profile_from_json(json{{"hidden", "jawOpen"}}, &err));
    CHECK_FALSE(profile_from_json(json{{"bypass", "yes"}}, &err));
    CHECK_FALSE(profile_from_json(json{{"params", 3}}, &err));
    CHECK_FALSE(profile_from_json(json::array(), &err));
}

TEST_CASE("remap param schema covers every ParamMap JSON key") {
    const json schema = param_schema();
    REQUIRE(schema.is_array());
    std::set<std::string> keys;
    const std::vector<std::string> groups = {"Source", "Input", "Shape", "Output", "Smoothing"};
    size_t last_group = 0;
    for (const auto &e : schema) {
        const std::string key = e.at("key");
        CAPTURE(key);
        CHECK(keys.insert(key).second);
        CHECK(e.at("label").is_string());
        CHECK(e.at("hint").is_string());
        const auto g = std::find(groups.begin(), groups.end(), e.at("group").get<std::string>());
        REQUIRE(g != groups.end());
        CHECK(size_t(g - groups.begin()) >= last_group);   // Grouped in display order.
        last_group = size_t(g - groups.begin());
        const std::string kind = e.at("kind");
        const std::set<std::string> kinds = {"number", "bool", "choice", "signal", "points", "one_euro",
                                             "combine_list"};
        CHECK(kinds.count(kind) == 1);
        if (kind == "number") {
            CHECK(e.at("min").get<double>() < e.at("max").get<double>());
            CHECK(e.at("step").get<double>() > 0);
        }
        if (kind == "choice") {
            CHECK(e.at("options").size() == e.at("labels").size());
            CHECK(e.at("options").size() > 1);
        }
        if (e.contains("show_if"))
            for (const auto &[k, v] : e.at("show_if").items())
                CHECK(std::any_of(schema.begin(), schema.end(), [&](const json &x) { return x.at("key") == k; }));
    }
    // The target is the map key, so the editor does not show it.
    const json param_json = to_json(ParamMap{});   // Named: items() would dangle on a temporary.
    for (const auto &[key, v] : param_json.items()) {
        CAPTURE(key);
        CHECK((key == "target" || keys.count(key)));
    }
    // Every choice option parses.
    for (const auto &e : schema) {
        if (e.at("key") == "curve")
            for (const auto &o : e.at("options"))
                CHECK(curve_from_string(o.get<std::string>()));
        if (e.at("key") == "combines")
            for (const auto &o : e.at("options"))
                CHECK(combine_from_string(o.get<std::string>()).value_or(Combine::None) != Combine::None);
        if (e.at("key") == "smoothing")
            for (const auto &o : e.at("options"))
                CHECK(smoothing_from_string(o.get<std::string>()));
    }
}

TEST_CASE("remap ProfileStore saves, loads, lists and removes profiles") {
    const auto dir = std::filesystem::temp_directory_path() / ("babble-remap-test-" + std::to_string(getpid()));
    std::filesystem::remove_all(dir);
    ProfileStore store(dir);
    CHECK(store.list().empty());
    CHECK(store.active() == "default");
    CHECK_FALSE(store.load("nope"));

    Profile p;
    p.name = "My face 1";
    ParamMap jaw = pm("jawOpen");
    jaw.gain = 1.5f;
    p.params.push_back(jaw);
    p.hidden = {"tongueOut"};
    std::string err;
    REQUIRE_MESSAGE(store.save(p, &err), err);
    Profile q;
    q.name = "alpha";
    REQUIRE(store.save(q));
    CHECK(store.list() == std::vector<std::string>{"My face 1", "alpha"});
    CHECK_FALSE(std::filesystem::exists(dir / "alpha.json.tmp"));

    auto back = store.load("My face 1", &err);
    REQUIRE_MESSAGE(back, err);
    CHECK(*back == p);

    // The file name wins over the name inside.
    std::filesystem::copy_file(dir / "alpha.json", dir / "beta.json");
    CHECK(store.load("beta")->name == "beta");

    CHECK(store.set_active("alpha"));
    CHECK(store.active() == "alpha");
    CHECK_FALSE(store.set_active("../x"));
    CHECK(store.active() == "alpha");

    {
        std::ofstream f(dir / "broken.json");
        f << "{not json";
    }
    CHECK_FALSE(store.load("broken", &err));
    CHECK(err.find("invalid JSON") != std::string::npos);

    CHECK(store.remove("alpha"));
    CHECK_FALSE(store.remove("alpha"));
    CHECK_FALSE(store.load("alpha"));

    Profile badname;
    badname.name = "../evil";
    CHECK_FALSE(store.save(badname, &err));
    CHECK_FALSE(store.load("../evil"));

    CHECK(ProfileStore::valid_name("a"));
    CHECK(ProfileStore::valid_name("Face profile_2.v-3"));
    CHECK_FALSE(ProfileStore::valid_name(""));
    CHECK_FALSE(ProfileStore::valid_name(".hidden"));
    CHECK_FALSE(ProfileStore::valid_name("a/b"));
    CHECK_FALSE(ProfileStore::valid_name("a\\b"));
    CHECK_FALSE(ProfileStore::valid_name(std::string(65, 'a')));
    CHECK(ProfileStore::valid_name(std::string(64, 'a')));
    std::filesystem::remove_all(dir);
}

TEST_CASE("remap RemapStage maps raw updates into the mapped state") {
    ExpressionState raw, mapped;
    const SignalId jaw = raw.add_signal("jawOpen");
    const SignalId lid = raw.add_signal("LeftEyeLid");
    raw.add_signal("_frame");

    RemapStage stage(raw, mapped, ThreadSpec{"remap-test", {}, 0});
    ParamMap p = pm("jawOpen");
    p.gain = 2;
    std::string err;
    CHECK(stage.set_param(p, &err));
    ParamMap badp = pm("jawOpen");
    badp.ema_alpha = 3;
    CHECK_FALSE(stage.set_param(badp, &err));
    CHECK_FALSE(err.empty());
    ParamMap virt = pm("lidInverse");
    virt.source = "LeftEyeLid";
    virt.invert = true;
    CHECK(stage.set_param(virt));
    stage.start();

    const auto value = [&](const std::string &name) {
        const auto s = mapped.snapshot();
        for (size_t i = 0; i < s.names.size(); i++)
            if (s.names[i] == name)
                return s.signals[i];
        return Signal{NAN, 0, 0};
    };
    // Pushes raw values and waits until the stage has written the mapped values of that update.
    const auto push = [&](float jv, float lv, uint64_t t) {
        std::pair<SignalId, Signal> v[] = {{jaw, Signal{jv, 0.9f, t}}, {lid, Signal{lv, 1.0f, t}}};
        raw.update(v);
        const uint64_t seq = raw.snapshot().seq;
        for (int i = 0; i < 400 && (stage.debug().seq < seq || value("LeftEyeLid").t_ns != t); i++)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return stage.debug().seq >= seq && value("LeftEyeLid").t_ns == t;
    };

    CHECK_FALSE(stage.debug_active());
    CHECK(stage.debug().outputs.empty());   // Asking turns the debug data on for the next updates.
    CHECK(stage.debug_active());
    REQUIRE(push(0.2f, 0.25f, 1000));
    CHECK(stage.updates() >= 1);
    CHECK(value("jawOpen").value == Approx(0.4f));
    CHECK(value("jawOpen").confidence == Approx(0.9f));
    CHECK(value("jawOpen").t_ns == 1000);
    CHECK(value("LeftEyeLid").value == Approx(0.25f));
    CHECK(value("lidInverse").value == Approx(0.75f));
    CHECK(value("_frame").t_ns == 0);

    auto dbg = stage.debug();
    CHECK(dbg.seq > 0);
    CHECK(dbg.outputs.size() == 4);

    // Profile changes apply to the next update.
    stage.set_bypass(true);
    CHECK(stage.profile().bypass);
    REQUIRE(push(0.3f, 0.5f, 2000));
    CHECK(value("jawOpen").value == Approx(0.3f));
    CHECK(value("lidInverse").value == Approx(0.75f));   // Bypass makes no virtual outputs, so it keeps its value.

    stage.set_bypass(false);
    CHECK(stage.remove_param("jawOpen"));
    CHECK_FALSE(stage.remove_param("jawOpen"));
    stage.calibrate_begin({"jawOpen"});
    CHECK(stage.calibrating());
    for (uint64_t i = 0; i < 4; i++)
        REQUIRE(push(0.1f + 0.2f * float(i), 0.5f, 3000 + i));
    const auto cal = stage.calibrate_end(true);
    REQUIRE(cal.size() == 1);
    CHECK(cal[0].min == Approx(0.1f));
    CHECK(cal[0].max == Approx(0.7f));
    CHECK_FALSE(stage.calibrating());
    CHECK(stage.profile().params.back().target == "jawOpen");

    stage.set_profile(Profile{});
    CHECK(stage.profile().params.empty());
    stage.stop();
    stage.stop();   // A second stop is harmless.
}
