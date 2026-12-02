// The face pipeline with a custom model: an ONNX model written by onnx_test_model.h, with a description next to it.
// Skipped where ONNX Runtime is not available.

#include <doctest/doctest.h>

#include "core/metrics.h"
#include "model/babble_mono_face.h"
#include "model/onnx_runner.h"
#include "state/expression_state.h"

#include "onnx_test_model.h"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>

using namespace babble;
using json = nlohmann::json;
using doctest::Approx;

TEST_CASE("the face pipeline runs a custom ONNX model and switches models live") {
    if (!OnnxRunner::available())
        return;
    const auto dir = std::filesystem::temp_directory_path() / ("babble-custom-face-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    {
        std::ofstream(dir / "mean.onnx", std::ios::binary) << babble_test::mean_model(32, 1);
        // Raw pixels (scale 1); the first value is jawOpen, the second a new signal, the third is dropped.
        std::ofstream(dir / "mean.json") << json{{"input", {{"scale", 1.0}}}, {"outputs", {"jawOpen", "customA", ""}}};
        std::ofstream(dir / "broken.onnx") << "not a model";
    }

    const json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    LatestSlot<StereoFrame> slot;
    auto make = [&](json cfg) {
        cfg["from"] = "face";
        cfg["model"] = "face_mono_224_fp16.pte";
        cfg["one_euro"] = false;
        cfg["calibration"] = {{"mode", "raw"}};
        PipelineDeps deps{"face", threads, [&](const std::string &s) { return s == "face" ? &slot : nullptr; }, state,
                          stats, {}, BABBLE_MODELS_DIR};
        auto p = std::make_unique<BabbleMonoFace>(cfg, std::move(deps));
        REQUIRE(p->init());
        return p;
    };

    auto p = make({{"model_source", "custom"}, {"custom_model", (dir / "mean.onnx").string()}});
    json info = p->info();
    CHECK(info["active"] == "custom");
    CHECK(info["backend"] == "onnx");
    CHECK(info["model"] == "mean.onnx");
    CHECK(info["input"] == json{1, 1, 32, 32});
    CHECK(info["outputs"] == 3);
    CHECK(info["signals"] == 2);
    CHECK(info["error"] == "");
    // The new output name is a signal now, so remap and the OSC router can use it.
    CHECK(state.snapshot().names.end() != std::find(state.snapshot().names.begin(), state.snapshot().names.end(), "customA"));

    // The input is the 32x32 image in raw pixel values (scale 1).
    std::vector<uint8_t> px(64 * 64, 100);
    Frame f;
    f.width = f.height = f.stride = 64;
    f.data = px.data();
    f.size = px.size();
    std::vector<float> in(32 * 32);
    p->prepare(f, in.data());
    CHECK(in[0] == Approx(100.0f));
    CHECK(in[32 * 32 - 1] == Approx(100.0f));

    // Live options: a bad value is refused; a good one waits for the pipeline thread.
    CHECK_FALSE(p->set_option("model_source", "bogus"));
    CHECK_FALSE(p->set_option("custom_model", 5));
    CHECK(p->set_option("model_source", "builtin"));
    CHECK(p->info()["pending"] == true);
    CHECK(p->info()["model_source"] == "builtin");

    // A custom model that cannot load falls back to the built-in model, with the error in the status.
    auto broken = make({{"model_source", "custom"}, {"custom_model", (dir / "broken.onnx").string()}});
    info = broken->info();
    CHECK(info["active"] == "builtin");
    CHECK(info["backend"] == "executorch");
    CHECK_FALSE(info["error"].get<std::string>().empty());
    auto missing = make({{"model_source", "custom"}, {"custom_model", "nope.onnx"}});
    CHECK(missing->info()["active"] == "builtin");
    CHECK(missing->info()["error"].get<std::string>().find("does not exist") != std::string::npos);

    // The built-in model keeps the Baballonia contract.
    auto builtin = make(json::object());
    CHECK(builtin->info()["active"] == "builtin");
    CHECK(builtin->info()["input"] == json{1, 1, 224, 224});
    CHECK(builtin->info()["outputs"] == 45);
    std::filesystem::remove_all(dir);
}
