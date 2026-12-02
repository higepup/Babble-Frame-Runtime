#pragma once

#include "model/model_runner.h"
#include "model/model_spec.h"
#include "model/pipeline.h"
#include "model/postprocess/face_post.h"
#include "model/postprocess/one_euro.h"

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace babble {

namespace face {
// The outputs of the Baballonia mono face model are also the signal names.
inline constexpr std::array<const char *, 45> kShapes = {
    "cheekPuffLeft",   "cheekPuffRight",   "cheekSuckLeft",     "cheekSuckRight",     "jawOpen",
    "jawForward",      "jawLeft",          "jawRight",          "noseSneerLeft",      "noseSneerRight",
    "mouthFunnel",     "mouthPucker",      "mouthLeft",         "mouthRight",         "mouthRollUpper",
    "mouthRollLower",  "mouthShrugUpper",  "mouthShrugLower",   "mouthClose",         "mouthSmileLeft",
    "mouthSmileRight", "mouthFrownLeft",   "mouthFrownRight",   "mouthDimpleLeft",    "mouthDimpleRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthStretchLeft", "mouthStretchRight", "tongueOut",          "tongueUp",
    "tongueDown",      "tongueLeft",       "tongueRight",       "tongueRoll",         "tongueBendDown",
    "tongueCurlUp",    "tongueSquish",     "tongueFlat",        "tongueTwistLeft",    "tongueTwistRight",
};
// These are the Baballonia OneEuroFilter defaults for this model.
inline constexpr OneEuroParams kOneEuro{0.5, 3.0, 1.0};
}

// The "babble_mono_face" pipeline runs a single-camera face model on a Babble face tracker: the built-in Baballonia
// mono face model, or a custom model (see model/model_spec.h).
//
// Config: "model" (the built-in .pte), "model_source" ("builtin" or "custom"), "custom_model" (a .pte or .onnx file,
// relative to <config dir>/models or absolute), "custom" (an optional inline ModelSpec that overrides the one in the
// <model>.json file next to the model). "model_source" and "custom_model" are live settings: the model is swapped on
// the pipeline thread before the next frame, and a model that fails to load leaves the current one running.
class BabbleMonoFace : public PipelineBase {
public:
    BabbleMonoFace(const nlohmann::json &cfg, PipelineDeps deps);
    ~BabbleMonoFace() override;
    bool init() override;
    bool set_option(const std::string &key, const nlohmann::json &value) override;
    nlohmann::json info() const override;

    // Convert one camera image into the input of the current model, which is public for the tests.
    void prepare(const Frame &f, float *input);

    // Where custom models live: <config dir>/models.
    static std::filesystem::path models_dir();

private:
    struct Model;
    std::unique_ptr<Model> load_model(bool custom, const std::string &custom_path, std::string *error);
    void process(const StereoFrame &frames) override;
    std::vector<std::pair<SignalId, Signal>> neutral(uint64_t now_ns) const override;
    void reset_session() override { reset_pending_ = true; }
    void apply_pending();

    struct Roi {
        uint32_t x = 0, y = 0, w = 0, h = 0;
    };
    Roi roi_;
    float gain_ = 1.0f;
    int quarter_turns_ = 0;
    bool flip_h_ = false, flip_v_ = false;
    std::unique_ptr<Model> model_;
    std::vector<SignalId> retired_;   // Signals of an earlier model that the current one does not write.

    std::vector<uint8_t> tmp_a_, tmp_b_, small_;
    uint64_t last_capture_ns_ = 0;
    std::atomic<bool> reset_pending_{false};

    // Model switching and status, shared with the main thread.
    mutable std::mutex mutex_;
    struct Request {
        bool custom = false;
        std::string path;
    };
    std::optional<Request> pending_;
    std::atomic<bool> has_pending_{false};
    bool custom_ = false;
    std::string custom_path_;
    nlohmann::json info_;
};

}
