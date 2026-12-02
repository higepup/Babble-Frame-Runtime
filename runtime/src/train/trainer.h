#pragma once

// Personal face model training: the runtime prompts the user through expressions, records the face camera with the
// expected blendshape values, and trains
//   1. a fast "correction" of the current face model's outputs (ridge regression, in C++, seconds), applied by the
//      remap stage (remap::FaceCorrection), and
//   2. optionally a full personal CNN with PyTorch on the headset (tools/train/train_face.py, minutes), loaded through
//      the face pipeline's custom-model mode.
//
// Every routine step is recorded on its own and kept in its own file, so one step (for example the tongue steps) can
// be recorded again on its own; training always uses the latest take of every recorded step.
//
// ---- Routine ----------------------------------------------------------------------------------------------------
// A routine is a list of steps. Each step has targets: the blendshape values of the expression at full strength
// (shapes not listed are 0). Timeline of one step, from its start (t = 0):
//   prep     prep_s     "get ready" (not recorded)
//   relax    relax_s    neutral face, label 0
//   ramp     ramp_s     move into the expression, label rises linearly 0 -> 1
//   hold     hold_s     hold it, label 1
//   release  release_s  relax again, label falls linearly 1 -> 0
// label(t) * targets[shape] is the expected value of each shape.
//
// ---- Files ------------------------------------------------------------------------------------------------------
// A session is a folder <data dir>/training/<session>/ with
//   session.json        {"name", "created", "routine": Routine JSON, "shapes": [the 45 label names],
//                        "image": {"width": 128, "height": 128}}
//   step_<id>.bin       the samples of the latest take of that step (written to .tmp and renamed when complete)
//   step_<id>.json      {"id", "samples", "recorded_at" (unix s), "duration_s", "base": bool (base outputs present),
//                        "quality": 0..1}
//   correction.json     the trained correction (remap::FaceCorrection JSON)
//   model/              CNN output: personal.onnx + personal.json (custom model description), train.log
// step_<id>.bin: a 16-byte header "BBLTRN01" + uint32 width + uint32 height, then samples of
//   uint64 t_ns, float32 label[45], float32 base[45] (NaN where the base model gave no value), uint8 image[w * h]
// little-endian. The image is the face camera frame resized (bilinear) to width x height grayscale, before any ROI
// (the face pipeline's ROI/rotate/flip are not applied; the USB source already rotates and flips each camera).
//
// ---- The PyTorch trainer (tools/train/train_face.py, packaged as resources/runtime/train/train_face.py) ----------
//   <python> train_face.py --session <session dir> --out <session dir>/model [--epochs N] [--threads N]
// Reads session.json and every step_*.bin, trains a small CNN on the images -> the labels of the shapes that the
// routine covers, and writes <out>/personal.onnx (input [1,1,H,W] float32 = pixel/255, output [1,K]) and
// <out>/personal.json (a model description: "input": {"size": [W, H], "scale": 1/255}, "outputs": [K shape names],
// "activation": "clamp01"). Progress on stdout, one JSON object per line:
//   {"event": "start", "samples": n, "shapes": k, "epochs": e}
//   {"event": "epoch", "epoch": i, "epochs": e, "loss": x, "val_loss": y}
//   {"event": "done", "model": "<path>", "val_loss": y}
//   {"event": "error", "message": "..."}
// Exit code 0 on success. It must only need torch and numpy (no onnx package: it writes the ONNX file itself).

#include "sink/sink.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace babble {
class ExpressionState;
}

namespace babble::train {

inline constexpr int kImageSize = 128;
inline constexpr size_t kShapeCount = 45;   // The Baballonia shapes (face::kShapes), the label vector.

struct Step {
    std::string id;            // [a-z0-9_]+, unique; also the file name.
    std::string label;         // Short name for lists ("Tongue out").
    std::string instruction;   // What to do, shown and spoken ("Stick your tongue straight out").
    std::map<std::string, float> targets;   // Shape -> value at full strength.
    double hold_s = 2.0;
    std::string group;         // For the lists: "Jaw", "Mouth", "Lips", "Cheeks", "Tongue", "Nose", "Neutral".
};

struct Routine {
    std::string name = "face";
    double prep_s = 2.5, relax_s = 1.0, ramp_s = 1.2, release_s = 1.2;
    std::vector<Step> steps;
    double step_duration(const Step &s) const { return relax_s + ramp_s + s.hold_s + release_s; }
};
Routine default_routine();
nlohmann::json to_json(const Routine &r);
std::optional<Routine> routine_from_json(const nlohmann::json &j, std::string *error = nullptr);
// The label (0..1) of a step at t seconds after the end of its prep, or nullopt outside the recorded part.
std::optional<float> step_label(const Routine &r, const Step &s, double t);

// What the UIs (the dashboard Train page and the web UI) show.
struct StepStatus {
    std::string id, label, group;
    bool recorded = false;
    uint32_t samples = 0;
    float quality = 0;         // 0..1: how well the current model already follows this step (low = needs training).
    double recorded_at = 0;    // Unix seconds, 0 if not recorded.
};
struct Status {
    bool available = false;    // False if there is no face source / pipeline.
    std::string session;       // The current session name.
    // The recording: idle, or one step (prep / relax / ramp / hold / release) of a queue of steps.
    enum class Phase { Idle, Prep, Relax, Ramp, Hold, Release };
    Phase phase = Phase::Idle;
    std::string step_id, step_label, instruction;
    float phase_left_s = 0;    // Seconds left in the current phase.
    float label = 0;           // The current label 0..1 (for a "follow the bar" animation).
    size_t queue_pos = 0, queue_len = 0;   // Position in the queue of steps being recorded.
    bool frames_ok = true;     // False if no face camera frames arrived in the last second while recording.
    std::vector<StepStatus> steps;
    // Training.
    bool correction_ready = false;   // A correction was trained for this session.
    bool correction_active = false;  // It is applied (remap profile).
    float correction_error = 0;      // The mean absolute error on the recorded data after the correction.
    bool cnn_available = false;      // Python with torch was found.
    std::string cnn_unavailable;     // Why not.
    bool cnn_running = false;
    float cnn_progress = 0;          // 0..1
    std::string cnn_text;            // "epoch 3/20, loss 0.012"
    std::string cnn_model;           // The trained model file, if any.
    std::string message;             // The last result or error, for a status line.
};
const char *to_string(Status::Phase p);
nlohmann::json to_json(const Status &s);

struct TrainerDeps {
    const ExpressionState *raw = nullptr;   // The raw values (the base model's outputs before remapping).
    std::string face_source = "face";       // The frame source of the face pipeline.
    std::filesystem::path data_dir;          // <data dir>; sessions go to <data_dir>/training.
    std::filesystem::path script;            // train_face.py
    std::string python;                      // The Python with torch; "" = not configured.
    std::filesystem::path models_dir;        // Where a trained CNN is copied for the custom-model mode.
    bool speak = true;                       // Speak the prompts with spd-say on the headset, if it is there.
};

// The recorder and the trainers. Frames come in on the pipeline threads (offer_frames); the main loop calls tick()
// (about 10 Hz) for the step timing and for the CNN process; everything else is called from the main loop or the
// web UI and is thread safe.
class Trainer : public ISink {
public:
    explicit Trainer(TrainerDeps deps);
    ~Trainer() override;
    bool start() override { return true; }
    void stop() override;
    bool wants_frames() const override { return true; }
    void offer_frames(const std::string &source, const StereoFrame &frames) override;

    const Routine &routine() const { return routine_; }
    // Opens (or creates) a session; "" = the latest session, or a new one if there is none.
    bool open_session(const std::string &name, std::string *error = nullptr);
    bool new_session(std::string *error = nullptr);
    std::vector<std::string> sessions() const;

    // Recording. Each recorded step replaces its earlier take only when it completes; stop() keeps the old take.
    bool record(const std::vector<std::string> &step_ids, std::string *error = nullptr);   // In this order.
    bool record_all(std::string *error = nullptr);
    bool record_missing(std::string *error = nullptr);   // The steps without a take.
    void stop_recording();
    bool forget(const std::string &step_id);   // Deletes the take of one step.

    // Training. The correction trains synchronously (fast) and returns it as remap::FaceCorrection JSON;
    // the CNN runs as a background process.
    std::optional<nlohmann::json> train_correction(std::string *error = nullptr);
    bool train_cnn(int epochs = 0, std::string *error = nullptr);
    void cancel_cnn();
    // The trained CNN copied into models_dir as personal-<session>.onnx (+ .json); returns its file name.
    std::optional<std::string> install_cnn(std::string *error = nullptr);

    void tick(uint64_t now_ns);
    Status status() const;
    // Called by the owner when the correction is applied or removed (for Status::correction_active).
    void set_correction_active(bool on);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Routine routine_;
};

}
