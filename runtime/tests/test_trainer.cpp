// The prompted recorder and the correction trainer, with a fast routine and synthetic frames and model outputs.

#include <doctest/doctest.h>

#include "core/clock.h"
#include "model/face_shapes.h"
#include "remap/remap.h"
#include "state/expression_state.h"
#include "train/trainer.h"

#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <set>
#include <thread>

using namespace babble;
using json = nlohmann::json;
using doctest::Approx;
namespace fs = std::filesystem;

TEST_CASE("training routine: the default routine is valid and the timeline gives the labels") {
    const train::Routine r = train::default_routine();
    REQUIRE(r.steps.size() > 20);
    std::set<std::string> ids, groups;
    for (const auto &s : r.steps) {
        CHECK(ids.insert(s.id).second);
        groups.insert(s.group);
        for (const auto &[shape, v] : s.targets)
            CHECK_MESSAGE(std::find(face::kShapes.begin(), face::kShapes.end(), shape) != face::kShapes.end(), shape);
    }
    CHECK(groups.count("Tongue"));
    std::string err;
    const auto back = train::routine_from_json(train::to_json(r), &err);
    REQUIRE_MESSAGE(back, err);
    CHECK(back->steps.size() == r.steps.size());
    CHECK_FALSE(train::routine_from_json(json{{"steps", {{{"id", "x"}, {"targets", {{"notAShape", 1}}}}}}}));
    CHECK_FALSE(train::routine_from_json(json{{"steps", {{{"id", "Bad Id"}}}}}));

    const train::Step &s = r.steps[1];
    CHECK_FALSE(train::step_label(r, s, -0.1));
    CHECK(*train::step_label(r, s, r.relax_s / 2) == 0.0f);
    CHECK(*train::step_label(r, s, r.relax_s + r.ramp_s / 2) == Approx(0.5f));
    CHECK(*train::step_label(r, s, r.relax_s + r.ramp_s + s.hold_s / 2) == 1.0f);
    CHECK_FALSE(train::step_label(r, s, r.step_duration(s) + 0.01));
}

namespace {

// A session folder with a very short routine: two steps of about 0.5 s.
std::string fast_session(const fs::path &data) {
    const std::string name = "session-test";
    fs::create_directories(data / "training" / name);
    train::Routine r;
    r.prep_s = 0.05;
    r.relax_s = 0.08;
    r.ramp_s = 0.1;
    r.release_s = 0.08;
    r.steps = {train::Step{"jaw_open", "Jaw open", "Open", {{"jawOpen", 1}}, 0.25, "Jaw"},
               train::Step{"smile", "Smile", "Smile", {{"mouthSmileLeft", 1}, {"mouthSmileRight", 1}}, 0.25, "Mouth"}};
    json shapes = json::array();
    for (const char *s : face::kShapes)
        shapes.push_back(s);
    std::ofstream(data / "training" / name / "session.json")
        << json{{"name", name}, {"routine", train::to_json(r)}, {"shapes", shapes}, {"image", {{"width", 128}, {"height", 128}}}};
    return name;
}

}

TEST_CASE("training: per-step takes, redo of one step, stop, forget and the correction") {
    const fs::path data = fs::temp_directory_path() / ("babble-train-test-" + std::to_string(getpid()));
    fs::remove_all(data);
    const std::string name = fast_session(data);

    ExpressionState raw;
    std::vector<SignalId> ids;
    for (const char *s : face::kShapes)
        ids.push_back(raw.add_signal(s));
    train::TrainerDeps deps;
    deps.raw = &raw;
    deps.data_dir = data;
    deps.speak = false;
    deps.python = "";   // No CNN here.
    train::Trainer t(deps);
    REQUIRE(t.open_session(name));
    REQUIRE(t.routine().steps.size() == 2);

    // A 64x64 face camera frame, and a "model" that only reaches half of each expression.
    std::vector<uint8_t> px(64 * 64, 80);
    auto frame = std::make_shared<Frame>();
    frame->width = frame->height = frame->stride = 64;
    frame->data = px.data();
    frame->size = px.size();
    const auto run_until_idle = [&](double model_gain, int max_ms = 5000) {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(max_ms)) {
            const train::Status st = t.status();
            if (st.phase == train::Status::Phase::Idle)
                return true;
            std::vector<std::pair<SignalId, Signal>> v;
            for (size_t i = 0; i < ids.size(); i++) {
                float target = 0;
                for (const auto &s : t.routine().steps)
                    if (s.id == st.step_id && s.targets.count(face::kShapes[i]))
                        target = s.targets.at(face::kShapes[i]);
                v.push_back({ids[i], Signal{float(model_gain * st.label * target) + 0.05f, 1, mono_ns()}});
            }
            raw.update(v);
            std::fill(px.begin(), px.end(), uint8_t(80 + 100 * st.label));
            StereoFrame sf;
            sf.left = frame;
            t.offer_frames("face", sf);
            t.offer_frames("eye", sf);   // Other sources are ignored.
            t.tick(mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };

    std::string err;
    CHECK_FALSE(t.record({"nope"}, &err));
    REQUIRE(t.record_all(&err));
    CHECK_FALSE(t.record_all(&err));   // Already recording.
    REQUIRE(run_until_idle(0.5));
    train::Status st = t.status();
    REQUIRE(st.steps.size() == 2);
    for (const auto &s : st.steps) {
        CHECK_MESSAGE(s.recorded, s.id);
        CHECK(s.samples > 20);
        CHECK(s.quality > 0.8f);   // The model follows the prompts (only weaker).
    }
    const fs::path dir = data / "training" / name;
    REQUIRE(fs::exists(dir / "step_jaw_open.bin"));
    REQUIRE(fs::exists(dir / "step_smile.bin"));
    const auto smile_time = fs::last_write_time(dir / "step_smile.bin");
    const auto jaw_size = fs::file_size(dir / "step_jaw_open.bin");
    CHECK(jaw_size == 16 + st.steps[0].samples * (8 + 45 * 4 * 2 + 128 * 128));

    // Redo only the jaw step: the smile take stays as it was.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(t.record({"jaw_open"}, &err));
    REQUIRE(run_until_idle(0.5));
    CHECK(fs::last_write_time(dir / "step_smile.bin") == smile_time);
    CHECK(t.status().steps[0].recorded);

    // A stopped take keeps the earlier one.
    REQUIRE(t.record({"smile"}, &err));
    t.stop_recording();
    CHECK(t.status().phase == train::Status::Phase::Idle);
    CHECK(fs::last_write_time(dir / "step_smile.bin") == smile_time);
    CHECK_FALSE(fs::exists(dir / "step_smile.bin.tmp"));
    CHECK(t.record_missing(&err) == false);   // Nothing is missing.

    // The correction learns that the model reaches only half: corrected = about 2 x (base - 0.05).
    const auto corr = t.train_correction(&err);
    REQUIRE_MESSAGE(corr, err);
    CHECK(fs::exists(dir / "correction.json"));
    CHECK(t.status().correction_ready);
    CHECK(t.status().correction_error < 0.05f);
    const auto fc = remap::face_correction_from_json(*corr);
    REQUIRE(fc);
    CHECK(fc->outputs == std::vector<std::string>{"jawOpen", "mouthSmileLeft", "mouthSmileRight"});
    remap::Engine e;
    remap::Profile p;
    p.correction = *fc;
    e.set_profile(p);
    ExpressionState::Snapshot snap;
    for (const char *s : face::kShapes) {
        snap.names.push_back(s);
        snap.signals.push_back(Signal{std::string(s) == "jawOpen" ? 0.3f : 0.05f, 1, 1});
    }
    std::vector<remap::Engine::Output> out;
    e.process(snap, 1, out);
    for (const auto &o : out)
        if (o.name == "jawOpen")
            CHECK(o.mapped.value == Approx(0.5f).epsilon(0.1));   // 2 x (0.3 - 0.05)
        else if (o.name == "tongueOut")
            CHECK(o.mapped.value == Approx(0.05f));               // Not an output: unchanged.

    // The CNN needs Python.
    CHECK_FALSE(t.status().cnn_available);
    CHECK_FALSE(t.train_cnn(0, &err));

    CHECK(t.forget("smile"));
    CHECK_FALSE(t.status().steps[1].recorded);
    CHECK_FALSE(fs::exists(dir / "step_smile.bin"));
    // Without a smile take, the correction must leave the smile shapes alone instead of learning "always 0".
    const auto jaw_only = t.train_correction(&err);
    REQUIRE_MESSAGE(jaw_only, err);
    CHECK((*jaw_only)["outputs"] == json{"jawOpen"});
    REQUIRE(t.record_missing(&err));   // Now smile is missing.
    t.stop_recording();
    fs::remove_all(data);
}
