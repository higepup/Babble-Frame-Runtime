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

// A recording set folder (in sets/, or directly in training/ like older runtimes) with a very short routine: two
// steps of about 0.5 s.
std::string fast_session(const fs::path &data, const std::string &name = "session-test", bool old_layout = false) {
    const fs::path dir = old_layout ? data / "training" / name : data / "training" / "sets" / name;
    fs::create_directories(dir);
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
    std::ofstream(dir / "session.json")
        << json{{"name", name}, {"created", 1000.0}, {"routine", train::to_json(r)}, {"shapes", shapes},
                {"image", {{"width", 128}, {"height", 128}}}};
    return name;
}

// The fake face camera and face model: the model reaches `gain` of each prompted expression.
struct FakeFace {
    ExpressionState raw;
    std::vector<SignalId> ids;
    std::vector<uint8_t> px = std::vector<uint8_t>(64 * 64, 80);
    std::shared_ptr<Frame> frame = std::make_shared<Frame>();
    FakeFace() {
        for (const char *s : face::kShapes)
            ids.push_back(raw.add_signal(s));
        frame->width = frame->height = frame->stride = 64;
        frame->data = px.data();
        frame->size = px.size();
    }
    bool run_until_idle(train::Trainer &t, double gain, int max_ms = 5000) {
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
                v.push_back({ids[i], Signal{float(gain * st.label * target) + 0.05f, 1, mono_ns()}});
            }
            raw.update(v);
            std::fill(px.begin(), px.end(), uint8_t(80 + 100 * st.label));
            StereoFrame sf;
            sf.left = frame;
            t.offer_frames("face", sf);
            t.tick(mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    }
};

fs::path temp_data(const char *tag) {
    const fs::path data = fs::temp_directory_path() / (std::string("babble-train-") + tag + "-" + std::to_string(getpid()));
    fs::remove_all(data);
    return data;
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
    REQUIRE(t.open_set(name));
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
    const fs::path dir = data / "training" / "sets" / name;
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
    const auto trained = t.train_correction(&err);
    REQUIRE_MESSAGE(trained, err);
    const json *corr = &trained->correction;
    CHECK(fs::exists(data / "training" / "models" / trained->id / "correction.json"));
    CHECK(fs::exists(data / "training" / "models" / trained->id / "model.json"));
    CHECK(t.status().correction_ready);
    CHECK(t.status().correction_error < 0.05f);
    const auto fc = remap::face_correction_from_json(*corr);
    REQUIRE(fc);
    CHECK(fc->model == trained->id);
    CHECK(fc->session == name);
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
    CHECK(jaw_only->correction["outputs"] == json{"jawOpen"});
    // Each run is a new model in the library; the earlier one is kept.
    CHECK(jaw_only->id != trained->id);
    CHECK(t.models().size() == 2);
    CHECK(t.models().front().id == jaw_only->id);   // Newest first.
    CHECK(t.latest_model("correction") == jaw_only->id);
    REQUIRE(t.record_missing(&err));   // Now smile is missing.
    t.stop_recording();
    fs::remove_all(data);
}

TEST_CASE("training sets: default set, new, copy, rename, delete, and the set that was open last") {
    const fs::path data = temp_data("sets");
    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.speak = false;
    {
        train::Trainer t(deps);
        std::string err;
        REQUIRE(t.open_set("", &err));   // Nothing yet: the default set is made.
        CHECK(t.status().set == "default");
        CHECK(fs::exists(data / "training" / "sets" / "default" / "session.json"));
        CHECK(t.sets() == std::vector<std::string>{"default"});

        // A take in the default set (written by hand: the recorder is tested above).
        const fs::path def = data / "training" / "sets" / "default";
        std::ofstream(def / "step_neutral.bin") << "x";
        std::ofstream(def / "step_neutral.json") << json{{"id", "neutral"}, {"samples", 42}, {"recorded_at", 5.0}};
        REQUIRE(t.open_set("default", &err));
        CHECK(t.status().steps[0].recorded);

        // Save a copy: the takes are copied, the default set stays open.
        REQUIRE_MESSAGE(t.copy_set("Evening light", &err), err);
        CHECK(t.status().set == "default");
        CHECK(fs::exists(data / "training" / "sets" / "Evening light" / "step_neutral.bin"));
        CHECK_FALSE(t.copy_set("Evening light", &err));   // Exists.
        CHECK_FALSE(t.copy_set("../escape", &err));
        CHECK_FALSE(t.copy_set(".hidden", &err));
        REQUIRE(t.copy_set("", &err));   // A dated name.
        CHECK(t.sets().size() == 3);
        CHECK(t.sets().front() == "default");
        const auto st = t.status();
        const auto it = std::find_if(st.sets.begin(), st.sets.end(), [](auto &s) { return s.name == "Evening light"; });
        REQUIRE(it != st.sets.end());
        CHECK(it->steps == 1);
        CHECK(it->samples == 42);

        // The default set keeps its name and cannot be deleted.
        CHECK_FALSE(t.rename_set("other", &err));
        CHECK_FALSE(t.delete_set("default", &err));

        // A new set opens empty; rename it; it is remembered as the open set.
        REQUIRE(t.create_set("tongue", &err));
        CHECK(t.status().set == "tongue");
        CHECK_FALSE(t.status().steps[0].recorded);
        CHECK_FALSE(t.rename_set("default", &err));
        REQUIRE(t.rename_set("tongue v2", &err));
        CHECK(t.status().set == "tongue v2");
        CHECK_FALSE(fs::exists(data / "training" / "sets" / "tongue"));
    }
    {
        train::Trainer t(deps);
        REQUIRE(t.open_set(""));
        CHECK(t.status().set == "tongue v2");
        // Deleting the open set opens the default set.
        std::string err;
        REQUIRE(t.delete_set("tongue v2", &err));
        CHECK(t.status().set == "default");
        CHECK(t.status().steps[0].recorded);
        CHECK_FALSE(t.delete_set("tongue v2", &err));
    }
    fs::remove_all(data);
}

TEST_CASE("training library: a correction learns only from takes of the built-in model") {
    const fs::path data = temp_data("library");
    fast_session(data, "mixed");
    FakeFace face;
    std::string base = "builtin:face.pte";
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.speak = false;
    deps.models_dir = data / "installed";
    deps.base_model = [&base] { return base; };
    train::Trainer t(deps);
    REQUIRE(t.open_set("mixed"));
    std::string err;

    // jaw_open with the built-in model, smile with a personal model.
    REQUIRE(t.record({"jaw_open"}, &err));
    REQUIRE(face.run_until_idle(t, 0.5));
    base = "custom:personal-p-1.onnx";
    REQUIRE(t.record({"smile"}, &err));
    REQUIRE(face.run_until_idle(t, 0.5));
    const auto st = t.status();
    CHECK(st.steps[0].base_model == "builtin:face.pte");
    CHECK(st.steps[1].base_model == "custom:personal-p-1.onnx");

    // Only the jaw take (built-in model) is used, whichever model runs now.
    const auto a = t.train_correction(&err);
    REQUIRE_MESSAGE(a, err);
    CHECK(a->correction["outputs"] == json{"jawOpen"});
    CHECK(t.status().message.find("1 step recorded on a personal model was left out") != std::string::npos);
    base = "builtin:face.pte";
    const auto m = t.model(a->id);
    REQUIRE(m);
    CHECK(m->kind == "correction");
    CHECK(m->set == "mixed");
    CHECK(m->base_model == "builtin");
    CHECK(m->steps == std::vector<std::string>{"jaw_open"});
    CHECK(m->error_after < m->error_before);

    // Applied: the library knows it is in use.
    t.set_correction_active(true, a->id);
    CHECK(t.model(a->id)->active);
    const auto loaded = t.load_correction(a->id, &err);
    REQUIRE(loaded);
    CHECK((*loaded)["model"] == a->id);
    CHECK((*loaded)["enabled"] == true);
    t.tick(mono_ns());
    CHECK(t.latest_model("correction") == a->id);

    // Rename survives a restart; delete removes it.
    REQUIRE(t.rename_model(a->id, "jaw fix: wide", &err));
    CHECK_FALSE(t.rename_model(a->id, "", &err));
    {
        train::Trainer t2(deps);
        REQUIRE(t2.open_set(""));
        CHECK(t2.status().set == "mixed");
        REQUIRE(t2.model(a->id));
        CHECK(t2.model(a->id)->name == "jaw fix: wide");
    }
    // Renaming the set keeps the models pointing at it.
    REQUIRE(t.rename_set("mixed 2", &err));
    CHECK(t.model(a->id)->set == "mixed 2");
    REQUIRE(t.delete_model(a->id, &err));
    CHECK_FALSE(t.model(a->id));
    CHECK_FALSE(fs::exists(data / "training" / "models" / a->id));
    CHECK_FALSE(t.delete_model(a->id, &err));
    CHECK_FALSE(t.install_personal(a->id, &err));   // Not a personal model (and gone).
    fs::remove_all(data);
}

TEST_CASE("training: sessions of older runtimes move to the sets, and their results to the library") {
    const fs::path data = temp_data("migrate");
    fast_session(data, "session-20260101-120000", true);
    const fs::path old = data / "training" / "session-20260101-120000";
    std::ofstream(old / "step_jaw_open.bin") << "x";
    std::ofstream(old / "step_jaw_open.json") << json{{"id", "jaw_open"}, {"samples", 10}};
    remap::FaceCorrection c;
    c.enabled = true;
    c.session = "session-20260101-120000";
    std::ofstream(old / "correction.json") << remap::to_json(c);
    fs::create_directories(old / "model");
    std::ofstream(old / "model" / "personal.onnx") << "onnx";
    std::ofstream(old / "model" / "personal.json") << "{}";

    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.speak = false;
    deps.models_dir = data / "installed";
    train::Trainer t(deps);
    REQUIRE(t.open_set(""));
    CHECK(t.status().set == "session-20260101-120000");   // The user lands where they left off.
    CHECK(t.status().steps[0].recorded);
    CHECK_FALSE(fs::exists(old));
    const auto models = t.models();
    REQUIRE(models.size() == 2);
    std::set<std::string> kinds;
    for (const auto &m : models) {
        kinds.insert(m.kind);
        CHECK(m.set == "session-20260101-120000");
        CHECK(m.steps == std::vector<std::string>{"jaw_open"});
    }
    CHECK(kinds == std::set<std::string>{"correction", "personal"});
    const std::string personal = t.latest_model("personal");
    REQUIRE_FALSE(personal.empty());
    std::string err;
    const auto file = t.install_personal(personal, &err);
    REQUIRE_MESSAGE(file, err);
    CHECK(*file == "personal-" + personal + ".onnx");
    CHECK(fs::exists(data / "installed" / *file));
    CHECK(t.sets() == std::vector<std::string>{"session-20260101-120000"});   // default is made when it is opened.
    REQUIRE(t.open_set("default"));
    fs::remove_all(data);
}

TEST_CASE("training library: takes recorded on a personal model train no correction") {
    const fs::path data = temp_data("personal_only");
    fast_session(data, "personal");
    FakeFace face;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.speak = false;
    deps.models_dir = data / "installed";
    deps.base_model = [] { return std::string("custom:personal-p-1.onnx"); };
    train::Trainer t(deps);
    REQUIRE(t.open_set("personal"));
    std::string err;
    REQUIRE(t.record({"jaw_open"}, &err));
    REQUIRE(face.run_until_idle(t, 0.5));
    CHECK_FALSE(t.train_correction(&err));
    CHECK(err.find("built-in model") != std::string::npos);
    CHECK(t.models().empty());
    fs::remove_all(data);
}
