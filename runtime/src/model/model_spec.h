#pragma once

// How a face model's tensors relate to the camera image and the output signals, so the face pipeline can run a
// custom model (an ExecuTorch .pte or an ONNX file) as well as the built-in one.
//
// The defaults are the Baballonia mono face contract: a [1, 1, 224, 224] grayscale input in 0..1 and one output with
// the 45 Baballonia blendshapes, so a model trained or exported with Baballonia needs no description at all.
// Any other model is described in JSON, either next to the model file (<model name>.json) or inline in the pipeline
// config ("custom"), for example:
//   {"input": {"layout": "nchw", "scale": 0.00392157, "mean": [0.5], "std": [0.5], "size": [224, 224]},
//    "output_index": 0, "outputs": ["jawOpen", "mouthFunnel", ...],
//    "activation": "sigmoid", "output_scale": 1, "output_offset": 0}

#include "model/model_runner.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace babble::model {

enum class Layout { Nchw, Nhwc };
enum class Activation { None, Sigmoid, Clamp01 };

struct ModelSpec {
    Layout layout = Layout::Nchw;
    // Each input value is (pixel * scale - mean[c]) / std[c], with the pixel in 0..255 and c the channel (a single
    // value is used for every channel). The camera is grayscale, so every channel gets the same pixel.
    float scale = 1.0f / 255.0f;
    std::vector<float> mean{0.0f}, std{1.0f};
    int width = 0, height = 0;   // Only used for dynamic image dimensions of the model (0 = 224).
    size_t output_index = 0;     // The output tensor that has the values.
    std::vector<std::string> outputs;   // The signal name of each output value, "" = drop. Empty = the defaults.
    Activation activation = Activation::None;
    float output_scale = 1, output_offset = 0;   // After the activation: v * scale + offset.
    bool operator==(const ModelSpec &) const = default;
};

// Missing keys keep the defaults. Returns nullopt with *error for a bad value.
std::optional<ModelSpec> spec_from_json(const nlohmann::json &j, std::string *error = nullptr);
nlohmann::json to_json(const ModelSpec &s);
// `over` replaces the keys that it has in `base` (a sidecar file and then the inline config).
nlohmann::json merge_spec_json(nlohmann::json base, const nlohmann::json &over);

// The image size and channel order that a model input tensor needs.
struct InputShape {
    size_t channels = 1, height = 0, width = 0;
    bool nhwc = false;
};
// Accepts [N, C, H, W] / [N, H, W, C] (N = 1), [C, H, W] / [H, W, C] and [H, W]. Dynamic dimensions (0 or less)
// take the spec's size (224 if unset), and dynamic batch / channel dimensions take 1.
std::optional<InputShape> input_shape(const TensorSpec &t, const ModelSpec &s, std::string *error = nullptr);
// The tensor shape with the dynamic dimensions filled in as input_shape() does.
std::vector<int64_t> resolved_shape(const TensorSpec &t, const InputShape &in);

// Fills the input tensor (height x width x channels values, in the shape's order) from a grayscale image of exactly
// in.width x in.height pixels.
void fill_input(const uint8_t *gray, size_t stride, const InputShape &in, const ModelSpec &s, float *out);

// Applies the activation, scale and offset in place.
void apply_outputs(const ModelSpec &s, float *v, size_t n);

// The signal name of each of the n output values: the spec's list, else `defaults` if it has exactly n names, else
// "out0", "out1", ... Returns nullopt with *error if the spec lists more names than the model has values.
std::optional<std::vector<std::string>> output_names(const ModelSpec &s, size_t n,
                                                     std::span<const char *const> defaults,
                                                     std::string *error = nullptr);

}
