// Runs a tiny ONNX model through OnnxRunner. The model is written here byte by byte (ONNX is protobuf), so the test
// needs no Python or model file; it is skipped where ONNX Runtime is not available (for example on the PC).

#include <doctest/doctest.h>

#include "model/onnx_runner.h"

#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace babble;
using doctest::Approx;

#include "onnx_test_model.h"

using babble_test::mean_model;


TEST_CASE("onnx runner: a missing library or file gives a clear error") {
    std::string why, version;
    if (!OnnxRunner::available(&why, &version)) {
        CHECK_FALSE(why.empty());
        OnnxRunner r;
        CHECK_FALSE(r.load("/nonexistent.onnx"));
        CHECK_FALSE(r.error().empty());
        MESSAGE("ONNX Runtime not available here: " << why);
        return;
    }
    MESSAGE("ONNX Runtime " << version);
    OnnxRunner r;
    CHECK_FALSE(r.load("/nonexistent/model.onnx"));
    CHECK_FALSE(r.error().empty());
}

TEST_CASE("onnx runner: loads, resolves a dynamic batch and runs a model") {
    if (!OnnxRunner::available())
        return;
    const auto path = std::filesystem::temp_directory_path() / ("babble-tiny-" + std::to_string(getpid()) + ".onnx");
    {
        std::ofstream f(path, std::ios::binary);
        f << mean_model(4);
    }
    OnnxRunner r;
    REQUIRE_MESSAGE(r.load(path), r.error());
    REQUIRE(r.inputs().size() == 1);
    REQUIRE(r.outputs().size() == 1);
    CHECK(r.inputs()[0].shape == std::vector<int64_t>{0, 1, 4, 4});   // The dynamic batch reads as 0.
    CHECK(r.inputs()[0].dtype == DType::F32);
    const std::vector<int64_t> shapes[] = {{1, 1, 4, 4}};
    REQUIRE_MESSAGE(r.resolve(shapes), r.error());
    CHECK(r.inputs()[0].shape == std::vector<int64_t>{1, 1, 4, 4});
    CHECK(r.outputs()[0].shape == std::vector<int64_t>{1, 3});

    std::vector<float> x(16, 0.5f), y(3, 0.0f);
    TensorView in[] = {{x.data(), &r.inputs()[0]}};
    TensorView out[] = {{y.data(), &r.outputs()[0]}};
    REQUIRE_MESSAGE(r.run(in, out), r.error());
    CHECK(y[0] == Approx(0.6f));
    CHECK(y[1] == Approx(1.2f));
    CHECK(y[2] == Approx(1.8f));
    // Again with other values: the session is reused.
    std::fill(x.begin(), x.end(), 1.0f);
    REQUIRE(r.run(in, out));
    CHECK(y[2] == Approx(3.3f));

    // A file that is not a model fails with a message instead of crashing.
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f << "not a model";
    }
    OnnxRunner bad;
    CHECK_FALSE(bad.load(path));
    CHECK_FALSE(bad.error().empty());
    std::filesystem::remove(path);
}
