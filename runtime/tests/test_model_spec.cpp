#include <doctest/doctest.h>

#include "model/model_spec.h"

#include <array>
#include <cmath>

using namespace babble;
using namespace babble::model;
using json = nlohmann::json;
using doctest::Approx;

namespace {
constexpr std::array<const char *, 3> kDefaults = {"a", "b", "c"};

TensorSpec tensor(std::vector<int64_t> shape) {
    TensorSpec t;
    t.name = "x";
    t.shape = std::move(shape);
    return t;
}
}

TEST_CASE("model spec: the defaults are the Baballonia mono face contract") {
    const auto s = spec_from_json(json::object());
    REQUIRE(s);
    CHECK(*s == ModelSpec{});
    const auto in = input_shape(tensor({1, 1, 224, 224}), *s);
    REQUIRE(in);
    CHECK(in->channels == 1);
    CHECK(in->width == 224);
    CHECK(in->height == 224);
    CHECK_FALSE(in->nhwc);
    // 0..255 -> 0..1, as the built-in model wants.
    const uint8_t px[4] = {0, 51, 102, 255};
    InputShape tiny{1, 2, 2, false};
    float out[4];
    fill_input(px, 2, tiny, *s, out);
    CHECK(out[0] == Approx(0.0f));
    CHECK(out[1] == Approx(0.2f));
    CHECK(out[3] == Approx(1.0f));
    CHECK(spec_from_json(nullptr));   // No description at all is fine.
}

TEST_CASE("model spec: JSON, merge and bad values") {
    const json j = {{"input", {{"layout", "nhwc"}, {"scale", 1.0}, {"mean", {127.5}}, {"std", {127.5}}, {"size", {96, 64}}}},
                    {"output_index", 1},
                    {"outputs", {"jawOpen", nullptr, "myShape"}},
                    {"activation", "sigmoid"},
                    {"output_scale", 2},
                    {"output_offset", -1}};
    const auto s = spec_from_json(j);
    REQUIRE(s);
    CHECK(s->layout == Layout::Nhwc);
    CHECK(s->width == 96);
    CHECK(s->height == 64);
    CHECK(s->outputs == std::vector<std::string>{"jawOpen", "", "myShape"});
    const auto back = spec_from_json(to_json(*s));
    REQUIRE(back);
    CHECK(*back == *s);

    // The inline config replaces single keys of the sidecar, and single keys inside "input".
    const json merged = merge_spec_json(j, {{"activation", "none"}, {"input", {{"scale", 0.5}}}});
    CHECK(merged["activation"] == "none");
    CHECK(merged["input"]["scale"] == 0.5);
    CHECK(merged["input"]["layout"] == "nhwc");

    std::string err;
    CHECK_FALSE(spec_from_json(json{{"input", {{"layout", "chw"}}}}, &err));
    CHECK_FALSE(spec_from_json(json{{"input", {{"std", {0}}}}}, &err));
    CHECK_FALSE(spec_from_json(json{{"input", {{"size", {0}}}}}, &err));
    CHECK_FALSE(spec_from_json(json{{"activation", "relu"}}, &err));
    CHECK_FALSE(spec_from_json(json{{"outputs", "jawOpen"}}, &err));
    CHECK_FALSE(spec_from_json(json{{"outputs", {"_frame"}}}, &err));
    CHECK_FALSE(spec_from_json(json{{"output_scale", "x"}}, &err));
    CHECK_FALSE(spec_from_json(json::array(), &err));
}

TEST_CASE("model spec: input shapes and dynamic dimensions") {
    ModelSpec s;
    auto in = input_shape(tensor({1, 3, 128, 160}), s);
    REQUIRE(in);
    CHECK(in->channels == 3);
    CHECK(in->height == 128);
    CHECK(in->width == 160);
    // Dynamic batch, channel and image dimensions: 1, 1 and the spec size (224 by default).
    in = input_shape(tensor({0, 0, 0, 0}), s);
    REQUIRE(in);
    CHECK(in->channels == 1);
    CHECK(in->width == 224);
    CHECK(resolved_shape(tensor({0, 0, 0, 0}), *in) == std::vector<int64_t>{1, 1, 224, 224});
    s.width = 96;
    s.height = 64;
    s.layout = Layout::Nhwc;
    in = input_shape(tensor({1, 0, 0, 1}), s);
    REQUIRE(in);
    CHECK(in->nhwc);
    CHECK(in->width == 96);
    CHECK(in->height == 64);
    CHECK(resolved_shape(tensor({1, 0, 0, 1}), *in) == std::vector<int64_t>{1, 64, 96, 1});
    in = input_shape(tensor({224, 224}), ModelSpec{});
    REQUIRE(in);
    CHECK(resolved_shape(tensor({224, 224}), *in) == std::vector<int64_t>{224, 224});

    std::string err;
    CHECK_FALSE(input_shape(tensor({2, 1, 224, 224}), ModelSpec{}, &err));   // Batch 2.
    CHECK_FALSE(input_shape(tensor({1, 5, 224, 224}), ModelSpec{}, &err));   // 5 channels.
    CHECK_FALSE(input_shape(tensor({1, 1, 4, 4}), ModelSpec{}, &err));       // Too small.
    CHECK_FALSE(input_shape(tensor({224}), ModelSpec{}, &err));
}

TEST_CASE("model spec: fill_input normalizes per channel in either layout") {
    ModelSpec s;
    s.scale = 1.0f;
    s.mean = {10, 20, 30};
    s.std = {2, 4, 5};
    const uint8_t px[2] = {50, 110};   // A 2x1 image.
    float nchw[6], nhwc[6];
    fill_input(px, 2, InputShape{3, 1, 2, false}, s, nchw);
    fill_input(px, 2, InputShape{3, 1, 2, true}, s, nhwc);
    // Channel-major: c0 for both pixels, then c1, then c2.
    CHECK(nchw[0] == Approx(20.0f));   // (50 - 10) / 2
    CHECK(nchw[1] == Approx(50.0f));   // (110 - 10) / 2
    CHECK(nchw[2] == Approx(7.5f));    // (50 - 20) / 4
    CHECK(nchw[5] == Approx(16.0f));   // (110 - 30) / 5
    // Pixel-major: the three channels of pixel 0, then of pixel 1.
    CHECK(nhwc[0] == Approx(20.0f));
    CHECK(nhwc[1] == Approx(7.5f));
    CHECK(nhwc[2] == Approx(4.0f));
    CHECK(nhwc[3] == Approx(50.0f));
}

TEST_CASE("model spec: outputs and names") {
    ModelSpec s;
    float v[3] = {0.0f, -2.0f, 3.0f};
    s.activation = Activation::Sigmoid;
    s.output_scale = 2;
    s.output_offset = -1;
    apply_outputs(s, v, 3);
    CHECK(v[0] == Approx(0.0f));   // sigmoid(0) * 2 - 1
    CHECK(v[1] == Approx(2.0f / (1.0f + std::exp(2.0f)) - 1.0f));
    float c[2] = {-0.5f, 1.5f};
    ModelSpec clamp;
    clamp.activation = Activation::Clamp01;
    apply_outputs(clamp, c, 2);
    CHECK(c[0] == 0.0f);
    CHECK(c[1] == 1.0f);

    auto names = output_names(ModelSpec{}, 3, kDefaults);
    REQUIRE(names);
    CHECK(*names == std::vector<std::string>{"a", "b", "c"});
    names = output_names(ModelSpec{}, 2, kDefaults);   // Not the default count: generic names.
    REQUIRE(names);
    CHECK(*names == std::vector<std::string>{"out0", "out1"});
    ModelSpec named;
    named.outputs = {"x", ""};
    names = output_names(named, 4, kDefaults);
    REQUIRE(names);
    CHECK(*names == std::vector<std::string>{"x", "", "", ""});   // Unnamed values are dropped.
    named.outputs = {"x", "y", "z"};
    std::string err;
    CHECK_FALSE(output_names(named, 2, kDefaults, &err));
    CHECK(err.find("3 outputs") != std::string::npos);
}
