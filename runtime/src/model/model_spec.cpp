#include "model/model_spec.h"

#include <algorithm>
#include <cmath>

namespace babble::model {

using json = nlohmann::json;

namespace {

bool fail(std::string *error, const std::string &msg) {
    if (error)
        *error = msg;
    return false;
}

bool read_floats(const json &v, std::vector<float> &out) {
    out.clear();
    if (v.is_number()) {
        out.push_back(v.get<float>());
        return true;
    }
    if (!v.is_array() || v.empty() || v.size() > 4)
        return false;
    for (const auto &x : v) {
        if (!x.is_number())
            return false;
        out.push_back(x.get<float>());
    }
    return true;
}

const char *to_string(Activation a) {
    return a == Activation::Sigmoid ? "sigmoid" : a == Activation::Clamp01 ? "clamp01" : "none";
}

}

std::optional<ModelSpec> spec_from_json(const json &j, std::string *error) {
    ModelSpec s;
    if (j.is_null())
        return s;
    if (!j.is_object()) {
        fail(error, "model spec: expected an object");
        return std::nullopt;
    }
    try {
        if (j.contains("input")) {
            const json &in = j.at("input");
            if (!in.is_object()) {
                fail(error, "input: expected an object");
                return std::nullopt;
            }
            if (in.contains("layout")) {
                const std::string l = in.at("layout").get<std::string>();
                if (l != "nchw" && l != "nhwc") {
                    fail(error, "input.layout: must be nchw or nhwc");
                    return std::nullopt;
                }
                s.layout = l == "nhwc" ? Layout::Nhwc : Layout::Nchw;
            }
            if (in.contains("scale"))
                s.scale = in.at("scale").get<float>();
            if (in.contains("mean") && !read_floats(in.at("mean"), s.mean)) {
                fail(error, "input.mean: expected a number or 1 to 4 numbers");
                return std::nullopt;
            }
            if (in.contains("std") && !read_floats(in.at("std"), s.std)) {
                fail(error, "input.std: expected a number or 1 to 4 numbers");
                return std::nullopt;
            }
            if (in.contains("size")) {
                const json &sz = in.at("size");
                if (!sz.is_array() || sz.size() != 2) {
                    fail(error, "input.size: expected [width, height]");
                    return std::nullopt;
                }
                s.width = sz[0].get<int>();
                s.height = sz[1].get<int>();
            }
        }
        if (j.contains("output_index"))
            s.output_index = j.at("output_index").get<size_t>();
        if (j.contains("outputs")) {
            const json &o = j.at("outputs");
            if (!o.is_array()) {
                fail(error, "outputs: expected an array of signal names");
                return std::nullopt;
            }
            for (const auto &n : o)
                s.outputs.push_back(n.is_null() ? std::string() : n.get<std::string>());
        }
        if (j.contains("activation")) {
            const std::string a = j.at("activation").get<std::string>();
            if (a == "none")
                s.activation = Activation::None;
            else if (a == "sigmoid")
                s.activation = Activation::Sigmoid;
            else if (a == "clamp01" || a == "clamp")
                s.activation = Activation::Clamp01;
            else {
                fail(error, "activation: must be none, sigmoid or clamp01");
                return std::nullopt;
            }
        }
        if (j.contains("output_scale"))
            s.output_scale = j.at("output_scale").get<float>();
        if (j.contains("output_offset"))
            s.output_offset = j.at("output_offset").get<float>();
    } catch (const json::exception &e) {
        fail(error, std::string("model spec: ") + e.what());
        return std::nullopt;
    }
    const auto finite = [](float v) { return std::isfinite(v); };
    if (!finite(s.scale) || !finite(s.output_scale) || !finite(s.output_offset) ||
        !std::all_of(s.mean.begin(), s.mean.end(), finite) || !std::all_of(s.std.begin(), s.std.end(), finite)) {
        fail(error, "model spec: numbers must be finite");
        return std::nullopt;
    }
    if (std::any_of(s.std.begin(), s.std.end(), [](float v) { return v == 0; })) {
        fail(error, "input.std: must not be 0");
        return std::nullopt;
    }
    if (s.width < 0 || s.height < 0 || s.width > 2048 || s.height > 2048) {
        fail(error, "input.size: must be in 0..2048");
        return std::nullopt;
    }
    for (const auto &n : s.outputs)
        if (!n.empty() && n[0] == '_') {
            fail(error, "outputs: names that start with '_' are internal");
            return std::nullopt;
        }
    return s;
}

json to_json(const ModelSpec &s) {
    json outputs = json::array();
    for (const auto &n : s.outputs)
        outputs.push_back(n);
    return {{"input",
             {{"layout", s.layout == Layout::Nhwc ? "nhwc" : "nchw"},
              {"scale", s.scale},
              {"mean", s.mean},
              {"std", s.std},
              {"size", {s.width, s.height}}}},
            {"output_index", s.output_index},
            {"outputs", outputs},
            {"activation", to_string(s.activation)},
            {"output_scale", s.output_scale},
            {"output_offset", s.output_offset}};
}

json merge_spec_json(json base, const json &over) {
    if (!base.is_object())
        base = json::object();
    if (!over.is_object())
        return base;
    for (const auto &[k, v] : over.items()) {
        if (k == "input" && v.is_object() && base.contains("input") && base["input"].is_object())
            for (const auto &[ik, iv] : v.items())
                base["input"][ik] = iv;
        else
            base[k] = v;
    }
    return base;
}

std::optional<InputShape> input_shape(const TensorSpec &t, const ModelSpec &s, std::string *error) {
    const auto &d = t.shape;
    const int64_t want_w = s.width > 0 ? s.width : 224, want_h = s.height > 0 ? s.height : 224;
    const auto dim = [](int64_t v, int64_t dyn) { return v > 0 ? v : dyn; };
    InputShape in;
    in.nhwc = s.layout == Layout::Nhwc;
    int64_t c = 1, h = 0, w = 0;
    if (d.size() == 4) {
        if (dim(d[0], 1) != 1) {
            fail(error, "input batch size must be 1");
            return std::nullopt;
        }
        if (in.nhwc) {
            h = dim(d[1], want_h);
            w = dim(d[2], want_w);
            c = dim(d[3], 1);
        } else {
            c = dim(d[1], 1);
            h = dim(d[2], want_h);
            w = dim(d[3], want_w);
        }
    } else if (d.size() == 3) {
        if (in.nhwc) {
            h = dim(d[0], want_h);
            w = dim(d[1], want_w);
            c = dim(d[2], 1);
        } else {
            c = dim(d[0], 1);
            h = dim(d[1], want_h);
            w = dim(d[2], want_w);
        }
    } else if (d.size() == 2) {
        h = dim(d[0], want_h);
        w = dim(d[1], want_w);
    } else {
        fail(error, "input must have 2, 3 or 4 dimensions");
        return std::nullopt;
    }
    if (c < 1 || c > 4) {
        fail(error, "input must have 1 to 4 channels, not " + std::to_string(c));
        return std::nullopt;
    }
    if (h < 8 || w < 8 || h > 2048 || w > 2048) {
        fail(error, "input image size " + std::to_string(w) + "x" + std::to_string(h) + " is not in 8..2048");
        return std::nullopt;
    }
    in.channels = size_t(c);
    in.height = size_t(h);
    in.width = size_t(w);
    return in;
}

std::vector<int64_t> resolved_shape(const TensorSpec &t, const InputShape &in) {
    const int64_t c = int64_t(in.channels), h = int64_t(in.height), w = int64_t(in.width);
    switch (t.shape.size()) {
    case 4:
        return in.nhwc ? std::vector<int64_t>{1, h, w, c} : std::vector<int64_t>{1, c, h, w};
    case 3:
        return in.nhwc ? std::vector<int64_t>{h, w, c} : std::vector<int64_t>{c, h, w};
    default:
        return {h, w};
    }
}

void fill_input(const uint8_t *gray, size_t stride, const InputShape &in, const ModelSpec &s, float *out) {
    const size_t C = in.channels, H = in.height, W = in.width;
    float mul[4], add[4];   // value = pixel * mul[c] + add[c]
    for (size_t c = 0; c < C; c++) {
        const float m = s.mean.empty() ? 0 : s.mean[std::min(c, s.mean.size() - 1)];
        const float d = s.std.empty() ? 1 : s.std[std::min(c, s.std.size() - 1)];
        mul[c] = s.scale / d;
        add[c] = -m / d;
    }
    if (in.nhwc) {
        for (size_t y = 0; y < H; y++)
            for (size_t x = 0; x < W; x++) {
                const float p = float(gray[y * stride + x]);
                for (size_t c = 0; c < C; c++)
                    *out++ = p * mul[c] + add[c];
            }
        return;
    }
    for (size_t c = 0; c < C; c++)
        for (size_t y = 0; y < H; y++) {
            const uint8_t *row = gray + y * stride;
            for (size_t x = 0; x < W; x++)
                *out++ = float(row[x]) * mul[c] + add[c];
        }
}

void apply_outputs(const ModelSpec &s, float *v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float x = v[i];
        if (s.activation == Activation::Sigmoid)
            x = 1.0f / (1.0f + std::exp(-x));
        else if (s.activation == Activation::Clamp01)
            x = std::clamp(x, 0.0f, 1.0f);
        v[i] = x * s.output_scale + s.output_offset;
    }
}

std::optional<std::vector<std::string>> output_names(const ModelSpec &s, size_t n,
                                                     std::span<const char *const> defaults, std::string *error) {
    std::vector<std::string> names;
    if (!s.outputs.empty()) {
        if (s.outputs.size() > n) {
            fail(error, "the spec names " + std::to_string(s.outputs.size()) + " outputs, but the model has " +
                            std::to_string(n) + " values");
            return std::nullopt;
        }
        names = s.outputs;
        names.resize(n);   // Values without a name are dropped.
        return names;
    }
    if (defaults.size() == n) {
        for (const char *d : defaults)
            names.emplace_back(d);
        return names;
    }
    for (size_t i = 0; i < n; i++)
        names.push_back("out" + std::to_string(i));
    return names;
}

}
