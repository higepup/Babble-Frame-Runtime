// Tests of the compiled remap plan, the combine steps, the input center, percentile calibration and the eye link.

#include <doctest/doctest.h>

#include "remap/remap.h"
#include "state/expression_state.h"

#include <map>
#include <set>
#include <string>
#include <vector>

using namespace babble;
using namespace babble::remap;
using json = nlohmann::json;
using doctest::Approx;

namespace {

constexpr uint64_t kMs = 1'000'000;

ExpressionState::Snapshot snap(const std::vector<std::pair<std::string, float>> &values, uint64_t t_ns = 1) {
    ExpressionState::Snapshot s;
    for (const auto &[n, v] : values) {
        s.names.push_back(n);
        s.signals.push_back(Signal{v, 1.0f, t_ns});
    }
    return s;
}

Engine engine_with(const ParamMap &p) {
    Engine e;
    Profile prof;
    prof.params.push_back(p);
    e.set_profile(prof);
    return e;
}

std::map<std::string, Engine::Output> run(Engine &e, const std::vector<std::pair<std::string, float>> &v,
                                          uint64_t t_ns) {
    std::vector<Engine::Output> out;
    e.process(snap(v, t_ns), t_ns, out);
    std::map<std::string, Engine::Output> m;
    for (const auto &o : out)
        m[o.name] = o;
    return m;
}

std::map<std::string, float> run_eyes(Engine &e, const std::vector<std::pair<std::string, float>> &v,
                                      uint64_t t_ns) {
    std::map<std::string, float> m;
    for (const auto &[n, o] : run(e, v, t_ns))
        m[n] = o.mapped.value;
    return m;
}

Engine linked(const EyeLink &l) {
    Engine e;
    Profile p;
    p.eye_link = l;
    e.set_profile(p);
    return e;
}

}

TEST_CASE("remap combine steps run in order and skip missing signals") {
    ParamMap p = default_for("jawOpen");
    p.combines = {CombineStep{Combine::Max, "mouthFunnel", 0.5f, 0.5f},       // max(0.2, 0.5 * 0.8) = 0.4
                  CombineStep{Combine::Add, "tongueOut", 1.0f, 0.5f},         // 0.4 + 0.1 = 0.5
                  CombineStep{Combine::Multiply, "notASignal", 1.0f, 0.5f},   // skipped
                  CombineStep{Combine::Average, "cheekPuffLeft", 1.0f, 0.5f}};   // (0.5 + 1.0) / 2
    p.clamp_output = false;
    Engine e = engine_with(p);
    auto m = run(e, {{"jawOpen", 0.2f}, {"mouthFunnel", 0.8f}, {"tongueOut", 0.1f}, {"cheekPuffLeft", 1.0f}}, 1);
    REQUIRE(m.count("jawOpen"));
    CHECK(m["jawOpen"].raw.value == Approx(0.75f));
    CHECK(m["jawOpen"].mapped.value == Approx(0.75f));

    // The older single second source loads as one step, and writes back as a list.
    const auto legacy = param_from_json(
        json{{"target", "LeftEyeLid"}, {"source_b", "RightEyeLid"}, {"combine", "average"}, {"combine_weight", 0.25}});
    REQUIRE(legacy);
    REQUIRE(legacy->combines.size() == 1);
    CHECK(legacy->combines[0].op == Combine::Average);
    CHECK(legacy->combines[0].source == "RightEyeLid");
    CHECK(legacy->combines[0].weight == Approx(0.25f));
    const json lj = to_json(*legacy);
    CHECK(lj.at("combines").size() == 1);
    CHECK_FALSE(lj.contains("source_b"));
    const auto none = param_from_json(json{{"target", "jawOpen"}, {"source_b", "x"}, {"combine", "none"}});
    REQUIRE(none);
    CHECK(none->combines.empty());

    // Bad steps.
    std::string err;
    CHECK_FALSE(param_from_json(json{{"target", "jawOpen"}, {"combines", 3}}, &err));
    CHECK_FALSE(param_from_json(json{{"target", "jawOpen"}, {"combines", {{{"op", "xor"}, {"source", "a"}}}}}, &err));
    CHECK_FALSE(param_from_json(json{{"target", "jawOpen"}, {"combines", {{{"op", "max"}}}}}, &err));
    CHECK(err.find("combines[0].source") != std::string::npos);
    CHECK_FALSE(param_from_json(json{{"target", "jawOpen"}, {"combines", {{{"op", "none"}, {"source", "a"}}}}}, &err));
    CHECK_FALSE(param_from_json(
        json{{"target", "jawOpen"}, {"combines", {{{"op", "average"}, {"source", "a"}, {"weight", 2}}}}}, &err));
    CHECK_FALSE(param_from_json(
        json{{"target", "jawOpen"}, {"combines", {{{"op", "add"}, {"source", "a"}, {"scale", 50}}}}}, &err));
    json many = json::array();
    for (int i = 0; i < 9; i++)
        many.push_back({{"op", "max"}, {"source", "a"}});
    CHECK_FALSE(param_from_json(json{{"target", "jawOpen"}, {"combines", many}}, &err));
}

TEST_CASE("remap input center scales each side on its own") {
    ParamMap p = default_for("LeftEyeX");   // Signed: out -1..1.
    p.in_min = -0.6f;
    p.in_max = 0.4f;
    p.use_center = true;
    p.in_center = 0.1f;
    CHECK(shape(p, 0.1f) == Approx(0.0f));
    CHECK(shape(p, 0.4f) == Approx(1.0f));
    CHECK(shape(p, -0.6f) == Approx(-1.0f));
    CHECK(shape(p, -0.25f) == Approx(-0.5f));
    CHECK(shape(p, 0.25f) == Approx(0.5f));
    // A reversed range keeps its direction.
    std::swap(p.in_min, p.in_max);
    CHECK(shape(p, 0.4f) == Approx(-1.0f));
    CHECK(shape(p, -0.6f) == Approx(1.0f));
    CHECK(shape(p, 0.1f) == Approx(0.0f));
    // JSON keeps it.
    const auto back = param_from_json(to_json(p));
    REQUIRE(back);
    CHECK(back->use_center);
    CHECK(back->in_center == Approx(0.1f));
}

TEST_CASE("remap calibration uses percentiles, so glitches do not stretch the range") {
    Engine e = engine_with(default_for("jawOpen"));
    e.calibrate_begin({"jawOpen"});
    uint64_t t = 1;
    run(e, {{"jawOpen", 0.0f}}, t++);   // A dip...
    for (int i = 0; i <= 100; i++)
        run(e, {{"jawOpen", 0.2f + 0.6f * float(i) / 100}}, t++);
    run(e, {{"jawOpen", 1.0f}}, t++);   // ...and a spike.
    const auto res = e.calibrate_end(true);
    REQUIRE(res.size() == 1);
    CHECK(res[0].min == Approx(0.0f));
    CHECK(res[0].max == Approx(1.0f));
    CHECK(res[0].p50 == Approx(0.5f).epsilon(0.02));
    REQUIRE(e.profile().params.size() == 1);
    const ParamMap &m = e.profile().params.front();
    CHECK(m.in_min == Approx(res[0].p5));
    CHECK(m.in_max == Approx(res[0].p95));
    CHECK(m.in_min > 0.2f);
    CHECK(m.in_max < 0.8f);
}

TEST_CASE("remap engine compiles a plan once and reuses it") {
    Engine e = engine_with(default_for("jawOpen"));
    const std::vector<std::string> names = {"jawOpen", "mouthFunnel"};
    CHECK(e.needs_compile(2));
    CHECK(e.compile(names));
    CHECK_FALSE(e.needs_compile(2));
    CHECK_FALSE(e.compile(names));
    CHECK(e.needs_compile(3));   // A new raw signal.
    REQUIRE(e.output_count() == 2);
    CHECK(e.output_name(0) == "jawOpen");
    CHECK(e.output_has_map(0));
    CHECK_FALSE(e.output_has_map(1));
    Signal raw[2] = {{0.4f, 1, 1}, {0.7f, 1, 1}}, mapped[2];
    e.run(raw, 2, 0, mapped);
    CHECK(mapped[0].value == Approx(0.4f));
    CHECK(mapped[1].value == Approx(0.7f));
    ParamMap p = default_for("jawOpen");
    p.gain = 2;
    Profile prof;
    prof.params = {p};
    e.set_profile(prof);
    CHECK(e.needs_compile(2));   // A profile change.
    CHECK(e.compile(names));
    raw[0].t_ns = raw[1].t_ns = 2;
    e.run(raw, 2, 0, mapped);
    CHECK(mapped[0].value == Approx(0.8f));
}

TEST_CASE("remap eye link syncs small lid differences and lets winks through") {
    EyeLink l;
    l.lid = LidLink::Sync;
    Engine e = linked(l);
    auto m = run_eyes(e, {{"LeftEyeLid", 0.9f}, {"RightEyeLid", 1.0f}}, 1 * kMs);
    CHECK(m["LeftEyeLid"] == Approx(0.95f));
    CHECK(m["RightEyeLid"] == Approx(0.95f));
    m = run_eyes(e, {{"LeftEyeLid", 0.0f}, {"RightEyeLid", 1.0f}}, 2 * kMs);   // A wink passes at once.
    CHECK(m["LeftEyeLid"] == Approx(0.0f));
    CHECK(m["RightEyeLid"] == Approx(1.0f));
    // Back to a small difference: the sync blends back in over sync_engage_s.
    m = run_eyes(e, {{"LeftEyeLid", 0.9f}, {"RightEyeLid", 1.0f}}, 12 * kMs);
    CHECK(m["LeftEyeLid"] < 0.92f);
    m = run_eyes(e, {{"LeftEyeLid", 0.9f}, {"RightEyeLid", 1.0f}}, 2000 * kMs);
    CHECK(m["LeftEyeLid"] == Approx(0.95f).epsilon(0.01));

    l.lid = LidLink::Average;
    Engine avg = linked(l);
    m = run_eyes(avg, {{"LeftEyeLid", 0.0f}, {"RightEyeLid", 1.0f}}, 1 * kMs);
    CHECK(m["LeftEyeLid"] == Approx(0.5f));
    CHECK(m["RightEyeLid"] == Approx(0.5f));
}

TEST_CASE("remap eye link couples a short one-sided close into a blink") {
    EyeLink l;
    l.blink_couple_ms = 130;
    Engine e = linked(l);
    auto m = run_eyes(e, {{"LeftEyeLid", 0.1f}, {"RightEyeLid", 0.9f}}, 1 * kMs);
    CHECK(m["RightEyeLid"] == Approx(0.1f));
    m = run_eyes(e, {{"LeftEyeLid", 0.1f}, {"RightEyeLid", 0.9f}}, 200 * kMs);   // Held: a wink.
    CHECK(m["RightEyeLid"] == Approx(0.9f));
}

TEST_CASE("remap eye link gaze modes") {
    const std::vector<std::pair<std::string, float>> converge = {
        {"LeftEyeLid", 1.0f}, {"RightEyeLid", 1.0f}, {"LeftEyeX", 0.3f},
        {"RightEyeX", -0.1f}, {"LeftEyeY", 0.2f},    {"RightEyeY", 0.0f}};
    EyeLink l;
    l.gaze = GazeLink::Vergence;
    Engine v = linked(l);
    auto m = run_eyes(v, converge, 1 * kMs);
    CHECK(m["LeftEyeX"] == Approx(0.25f));    // mid 0.1 + inward turn clamped to 0.15
    CHECK(m["RightEyeX"] == Approx(-0.05f));
    CHECK(m["LeftEyeY"] == Approx(0.1f));     // shared vertical
    CHECK(m["RightEyeY"] == Approx(0.1f));
    Engine d = linked(l);
    m = run_eyes(d, {{"LeftEyeX", -0.2f}, {"RightEyeX", 0.2f}, {"LeftEyeY", 0.0f}, {"RightEyeY", 0.0f}}, 1 * kMs);
    CHECK(m["LeftEyeX"] == Approx(0.0f));     // No outward turn.
    CHECK(m["RightEyeX"] == Approx(0.0f));

    l.gaze = GazeLink::Cyclopean;
    Engine c = linked(l);
    m = run_eyes(c, converge, 1 * kMs);
    CHECK(m["LeftEyeX"] == Approx(0.1f));
    CHECK(m["RightEyeX"] == Approx(0.1f));

    l.gaze = GazeLink::DominantRight;
    Engine r = linked(l);
    m = run_eyes(r, converge, 1 * kMs);
    CHECK(m["LeftEyeX"] == Approx(-0.1f));
    CHECK(m["LeftEyeY"] == Approx(0.0f));

    // Independent gaze with closed_follows: a closed eye copies the open eye plus the usual offset.
    EyeLink f;
    f.closed_follows = true;
    Engine cf = linked(f);
    run_eyes(cf,
             {{"LeftEyeLid", 1.0f}, {"RightEyeLid", 1.0f}, {"LeftEyeX", 0.2f}, {"RightEyeX", 0.1f},
              {"LeftEyeY", 0.0f}, {"RightEyeY", 0.0f}},
             1 * kMs);
    m = run_eyes(cf,
                 {{"LeftEyeLid", 0.0f}, {"RightEyeLid", 1.0f}, {"LeftEyeX", -0.9f}, {"RightEyeX", 0.3f},
                  {"LeftEyeY", 0.8f}, {"RightEyeY", 0.0f}},
                 2 * kMs);
    CHECK(m["LeftEyeX"] == Approx(0.4f));
    CHECK(m["LeftEyeY"] == Approx(0.0f));

    // Off (the default) changes nothing.
    Engine off = linked(EyeLink{});
    m = run_eyes(off, converge, 1 * kMs);
    CHECK(m["LeftEyeX"] == Approx(0.3f));
    CHECK(m["RightEyeX"] == Approx(-0.1f));
}

TEST_CASE("remap eye link JSON round trip and schema") {
    EyeLink l = recommended_eye_link();
    l.sync_below = 0.2f;
    l.gaze = GazeLink::DominantLeft;
    const auto back = eye_link_from_json(to_json(l));
    REQUIRE(back);
    CHECK(*back == l);
    Profile p;
    p.eye_link = l;
    const auto pb = profile_from_json(to_json(p));
    REQUIRE(pb);
    CHECK(pb->eye_link == l);
    const auto old = profile_from_json(json{{"params", json::array()}});   // Older profiles: links off.
    REQUIRE(old);
    CHECK(old->eye_link == EyeLink{});
    CHECK_FALSE(profile_from_json(json{{"eye_link", {{"lid", "glue"}}}}));
    CHECK_FALSE(profile_from_json(json{{"eye_link", {{"vergence_max", 3}}}}));
    CHECK_FALSE(profile_from_json(json{{"eye_link", 1}}));

    const json schema = eye_link_schema();
    const json lj = to_json(EyeLink{});
    std::set<std::string> keys;
    for (const auto &e : schema)
        keys.insert(e.at("key").get<std::string>());
    for (const auto &[k, v] : lj.items())
        CHECK_MESSAGE(keys.count(k), k);
    for (const auto &e : schema)
        if (e.at("key") == "lid" || e.at("key") == "gaze")
            for (const auto &o : e.at("options"))
                CHECK((lid_link_from_string(o.get<std::string>()) || gaze_link_from_string(o.get<std::string>())));
}
