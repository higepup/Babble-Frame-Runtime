#pragma once

// An IModelRunner for ONNX models, with ONNX Runtime loaded at run time (dlopen), so the runtime builds and runs
// without it and only ONNX models need it. The library is libonnxruntime.so.1 next to the babble-runtime binary
// (the build copies it there), or the file in $BABBLE_ONNXRUNTIME, or the build tree's copy for tests.
// It is loaded with RTLD_DEEPBIND because babble-runtime links libstdc++ statically: ONNX Runtime then keeps using
// its own libstdc++ instead of the runtime's copy.

#include "model/model_runner.h"

#include <memory>
#include <string>
#include <vector>

namespace babble {

class OnnxRunner : public IModelRunner {
public:
    OnnxRunner();
    ~OnnxRunner() override;

    bool load(const std::filesystem::path &model) override;
    std::span<const TensorSpec> inputs() const override { return inputs_; }
    std::span<const TensorSpec> outputs() const override { return outputs_; }
    bool run(std::span<const TensorView> in, std::span<TensorView> out) override;
    bool resolve(std::span<const std::vector<int64_t>> input_shapes) override;

    const std::string &error() const { return error_; }   // Why the last load or run failed.

    // True if ONNX Runtime can be loaded; otherwise *why says what is missing. *version gets its version.
    static bool available(std::string *why = nullptr, std::string *version = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<TensorSpec> inputs_, outputs_;
    std::string error_;
};

}
