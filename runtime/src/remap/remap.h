#pragma once

// Remapping of tracked values between the pipelines and the outputs.
//
//   pipelines -> raw ExpressionState -> RemapStage (Engine) -> mapped ExpressionState -> sinks (OSC, VRCFT, ...)
//
// Each output signal can have a ParamMap. A signal without a ParamMap passes through unchanged, and internal signals
// (names that start with '_') always pass through unchanged.
//
// The order of the steps for one value, which Trace records for the debug views:
//   1. source     read `source` (default: the target name), then apply each step of `combines` in order
//   2. normalize  (v - in_min) / (in_max - in_min), clamped to 0..1 when clamp_input is set
//                 (auto_calibrate replaces in_min / in_max with the range seen so far)
//   3. deadzone   below `deadzone` -> 0, above `ceiling` -> 1, rescaled in between, then `center_deadzone` around 0.5
//   4. invert     1 - v
//   5. curve      the shaping curve (linear, gamma, smoothstep, ...)
//   6. gain       v * gain + offset
//   7. output     0..1 -> out_min..out_max, blended with the source by `mix`, then clamped to the output range when
//                 clamp_output is set
//   8. smoothing  EMA or One Euro over time, then `hysteresis`
//   9. rate limit at most max_speed units per second (0 = off), max_speed_fall when falling, then `snap`
// Signed signals (gaze X/Y, which use -1..1) use in_min = -1 and out_min = -1, so the same steps apply.
// A source sample with a confidence below min_confidence holds the last output.

#include "model/postprocess/one_euro.h"
#include "state/expression_state.h"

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
#include <utility>
#include <vector>

namespace babble {
struct ThreadSpec;
}

namespace babble::remap {

enum class Curve {
    Linear,       // v
    Gamma,        // v ^ curve_amount (amount > 1 suppresses small values, < 1 boosts them)
    SmoothStep,   // 3v^2 - 2v^3
    EaseIn,       // sine ease-in
    EaseOut,      // sine ease-out
    Sigmoid,      // logistic curve with steepness curve_amount, rescaled to pass through 0 and 1
    Expo,         // (e^(a*v) - 1) / (e^a - 1) with a = curve_amount (a may be negative)
    Points,       // piecewise linear through `points`, which are sorted by x and include x = 0 and x = 1 implicitly
};
enum class Combine { None, Max, Min, Average, Add, Subtract, Multiply };
enum class Smoothing { None, Ema, OneEuro };

const char *to_string(Curve c);
const char *to_string(Combine c);
const char *to_string(Smoothing s);
std::optional<Curve> curve_from_string(const std::string &s);
std::optional<Combine> combine_from_string(const std::string &s);
std::optional<Smoothing> smoothing_from_string(const std::string &s);

// One combine step: value = op(value so far, scale * signal), e.g. max(jawOpen, 0.5 * mouthFunnel).
struct CombineStep {
    Combine op = Combine::Max;      // Not None.
    std::string source;             // The signal that the step reads.
    float scale = 1;                // Multiplies the signal before the operation.
    float weight = 0.5f;            // Average only: the weight of this signal (0.5 = plain average of the two).
    bool operator==(const CombineStep &) const = default;
};
inline constexpr size_t kMaxCombineSteps = 8;

struct ParamMap {
    std::string target;             // The output signal name, which is the key of the map.
    std::string source;             // The input signal, or "" for the target name.
    // Applied in order to the source. A step whose signal does not exist yet is skipped. Profiles from before the
    // list had one second source ("source_b", "combine", "combine_weight"), which loads as one step.
    std::vector<CombineStep> combines;

    bool enabled = true;            // False passes the source value through unchanged.
    bool mute = false;              // True always outputs mute_value.
    float mute_value = 0;

    float in_min = 0, in_max = 1;
    // A two-sided input range: in_center maps to the middle of the output (0 for gaze) and each side is scaled on
    // its own, so a gaze that reaches further one way still centres where the eye looks straight ahead.
    bool use_center = false;
    float in_center = 0;
    bool clamp_input = true;
    float deadzone = 0, ceiling = 1;   // These use the normalized 0..1 range.
    bool invert = false;
    Curve curve = Curve::Linear;
    float curve_amount = 1;
    std::vector<std::pair<float, float>> points;
    float gain = 1, offset = 0;
    float out_min = 0, out_max = 1;
    bool clamp_output = true;

    Smoothing smoothing = Smoothing::None;
    float ema_alpha = 0.5f;            // The weight of the new value, 0..1 (1 = no smoothing).
    OneEuroParams one_euro{};
    float max_speed = 0;               // Units per second, 0 = off.

    // Added options (each default is a no-op).
    float center_deadzone = 0;        // A deadzone around the normalized middle (0.5), for signed signals, 0..0.45.
    float mix = 1;                     // The strength of the mapping: 0 = the source value, 1 = fully mapped.
    bool auto_calibrate = false;       // Widens the input range to the source range seen so far (Baballonia style).
    float min_confidence = 0;          // Holds the last output while the source confidence is below this.
    float ema_alpha_fall = 0;          // The EMA weight while the value falls, 0 = the same as ema_alpha.
    float max_speed_fall = 0;          // The rate limit while the value falls, 0 = the same as max_speed.
    float hysteresis = 0;              // Ignores changes smaller than this fraction of the output range.
    float snap = 0;                    // Snaps to out_min / out_max within this fraction of the output range.

    bool operator==(const ParamMap &) const = default;
};

// The default ParamMap for a signal name: signed range for the gaze signals (…EyeX / …EyeY), 0..1 otherwise.
ParamMap default_for(const std::string &target);
bool is_signed_signal(const std::string &name);

// Describes every ParamMap field for the UI, which builds its editor from this list, so a new field only needs a
// schema entry. Each entry: {"key", "label", "hint", "group", "kind": "number"|"bool"|"choice"|"signal"|"points"|
// "one_euro", "min", "max", "step", "signed_min" (min for signed signals), "options": [...], "labels": [...],
// "show_if": {"key": value}}. Groups in display order: "Source", "Input", "Shape", "Output", "Smoothing".
nlohmann::json param_schema();

nlohmann::json to_json(const ParamMap &p);
// Missing keys keep the defaults of default_for(target). Returns nullopt and sets *error for a bad value.
std::optional<ParamMap> param_from_json(const nlohmann::json &j, std::string *error = nullptr);

// Links the left and right eye after the per-signal mapping, so the two eyes of an avatar move together where they
// should (in the manner of EyeTrackVR's eye coupling, Baballonia's StabilizeEyes and VRCFT's EyeLid Blend). It works on
// the mapped values: Lid 1 = open, X/Y -1..1 with +X to the right.
enum class LidLink {
    Independent,   // No change.
    Sync,          // Small differences are averaged away; a big difference (a wink) passes through.
    Average,       // Both eyes get the average.
};
enum class GazeLink {
    Independent,    // No change.
    Vergence,       // One shared direction plus a limited inward turn (convergence), no outward turn.
    Cyclopean,      // Both eyes get the same direction.
    DominantLeft,   // Both eyes follow the left eye.
    DominantRight,  // Both eyes follow the right eye.
};
const char *to_string(LidLink l);
const char *to_string(GazeLink g);
std::optional<LidLink> lid_link_from_string(const std::string &s);
std::optional<GazeLink> gaze_link_from_string(const std::string &s);

struct EyeLink {
    LidLink lid = LidLink::Independent;
    float sync_below = 0.12f;        // Sync: lid differences up to this are averaged fully...
    float sync_ratio = 2.5f;         // ...and differences above sync_below * sync_ratio pass through (a wink).
    float sync_engage_s = 0.25f;     // Sync: the time to blend back in after a wink (it lets go at once).
    float blink_couple_ms = 0;       // A lopsided close (one < 0.35, the other > 0.6) shorter than this closes both.
    bool link_widen = false;         // Applies the lid sync to Widen and Squint as well (threshold 0.10).
    bool link_squint = false;
    GazeLink gaze = GazeLink::Independent;
    bool shared_vertical = true;     // Linked gaze: one Y for both eyes, weighted by how open each eye is.
    float vergence_max = 0.15f;      // Vergence: the most inward turn per eye (in -1..1 units).
    float vergence_gain = 1;         // Vergence: scales the measured inward turn.
    float vergence_smooth_s = 0.15f; // Vergence: the time constant of the inward-turn filter.
    bool closed_follows = false;     // An eye below closed_below copies the open eye's gaze (plus their usual offset).
    float closed_below = 0.25f;
    bool operator==(const EyeLink &) const = default;
};
nlohmann::json to_json(const EyeLink &l);
std::optional<EyeLink> eye_link_from_json(const nlohmann::json &j, std::string *error = nullptr);
// The EyeLink fields for the UI, in the format of param_schema().
nlohmann::json eye_link_schema();
// The settings the UI offers as "recommended": lid sync with blink coupling, linked widen and squint, vergence gaze.
EyeLink recommended_eye_link();

// A personal linear correction of the face model's outputs, trained from a prompted recording (train::Trainer):
// for each output, value = clamp(sum_i w[i] * input_i + bias, out_min, out_max), blended with the uncorrected value
// by `mix`. It runs on the raw values before the per-signal mapping; signals that are not outputs pass unchanged.
struct FaceCorrection {
    bool enabled = false;
    std::string session;                    // The recording set it was trained from.
    std::string model;                      // Its id in the trainer's model library ("" for older corrections).
    std::vector<std::string> inputs, outputs;
    std::vector<float> weights;             // outputs.size() rows of inputs.size() + 1 values (the last is the bias).
    float mix = 1;
    float out_min = 0, out_max = 1;
    bool operator==(const FaceCorrection &) const = default;
};
nlohmann::json to_json(const FaceCorrection &c);
std::optional<FaceCorrection> face_correction_from_json(const nlohmann::json &j, std::string *error = nullptr);

// A personal eye calibration, measured with gaze dots in VR (train::EyeCalibrator). For each eye (0 = left, 1 = right):
//   X' = gx[0] * X + gx[1] * Y + gx[2],  Y' = gy[0] * X + gy[1] * Y + gy[2]   (the raw gaze in its -1..1 units)
//   Lid' = (Lid - closed) / (1 - closed)   the eye pipeline keeps the relaxed-open lid at 1 by itself, so only the
//                                          closed level is measured, as a fraction of it, and it does not go stale
//   Widen' = Widen / wide,  Squint' = (Squint - squint_min) / (squint_max - squint_min)
// each clamped to its range (gaze -1..1, the rest 0..1). A part that was not measured passes unchanged. It runs on the
// raw values before the per-signal mapping, after the face correction.
struct EyeCalibration {
    bool enabled = false;
    std::string id;                         // Its id in the eye calibration library ("" if not from the library).
    struct Eye {
        bool gaze = false;
        std::array<float, 3> gx{1, 0, 0}, gy{0, 1, 0};
        bool lid = false;
        float closed = 0;
        bool widen = false;
        float wide = 1;
        bool squint = false;
        float squint_min = 0, squint_max = 1;
        bool operator==(const Eye &) const = default;
    };
    std::array<Eye, 2> eyes{};
    bool operator==(const EyeCalibration &) const = default;
};
nlohmann::json to_json(const EyeCalibration &c);
std::optional<EyeCalibration> eye_calibration_from_json(const nlohmann::json &j, std::string *error = nullptr);
// Applies one eye's calibration to raw values (any pointer may be null for a missing signal).
void apply_eye_calibration(const EyeCalibration::Eye &e, float *x, float *y, float *lid, float *widen, float *squint);

struct Profile {
    std::string name = "default";
    bool bypass = false;                    // True passes every value through unchanged.
    std::vector<ParamMap> params;           // At most one entry per target.
    std::vector<std::string> hidden;        // Output signals that are dropped (not sent to any sink).
    EyeLink eye_link;
    FaceCorrection correction;
    EyeCalibration eye_calibration;
    bool operator==(const Profile &) const = default;
};
nlohmann::json to_json(const Profile &p);
std::optional<Profile> profile_from_json(const nlohmann::json &j, std::string *error = nullptr);

// The value after each step, for the debug views.
struct Trace {
    float source = 0, normalized = 0, deadzoned = 0, curved = 0, gained = 0, output = 0, smoothed = 0, final = 0;
};

// The stateless part of the mapping (steps 1 to 7 for one already-combined input), which the UI also uses to draw the
// transfer curve. It writes each step to *trace if it is not null.
float shape(const ParamMap &p, float source_value, Trace *trace = nullptr);
// Combines two inputs as `p.combine` says.
float combine(Combine c, float a, float b);
// The same with the weight of b for Combine::Average (0.5 = plain average).
float combine(Combine c, float a, float b, float weight);

// The stateful mapper for all signals. It is not thread safe; RemapStage serialises access.
//
// The profile is compiled into a plan for one list of raw signal names: every output knows the index of its source,
// its combine signals and its ParamMap, so an update does no name lookups and no allocation. The plan is made again
// only when the profile or the raw signal list changes (signals are only ever added).
class Engine {
public:
    Engine();
    ~Engine();
    Engine(Engine &&) noexcept;
    Engine &operator=(Engine &&) noexcept;

    void set_profile(Profile p);
    const Profile &profile() const { return profile_; }

    struct Output {
        std::string name;
        Signal raw;                // The source value (combined, before mapping).
        Signal mapped;
        Trace trace;
        bool has_map = false;      // False for pass-through signals.
    };
    // Maps one raw snapshot. `out` gets one entry per output signal: every raw signal that is not hidden plus every
    // ParamMap target that is not a raw signal (a virtual output made from other sources). This is the convenient
    // form of compile() + run() for tests and tools.
    void process(const ExpressionState::Snapshot &raw, uint64_t now_ns, std::vector<Output> &out);
    void reset_filters();

    // The fast path. compile() makes the plan for these raw names if the profile or the names changed since the last
    // plan (it is cheap to call on every update). The outputs are in a fixed order until the next real compile.
    // Returns true if it made a new plan.
    bool compile(const std::vector<std::string> &raw_names);
    // True if run() needs a compile() first: no plan, a profile change, or a different number of raw signals (for a
    // source that only adds signals, as ExpressionState does, the count is enough).
    bool needs_compile(size_t raw_count) const;
    size_t output_count() const;
    const std::string &output_name(size_t i) const;
    bool output_has_map(size_t i) const;
    // Maps the raw values (indexed like the compiled names; n may be larger) into mapped[output_count()]. source and
    // traces, if not null, get the combined source value and the steps of each output (for the debug views).
    void run(const Signal *raw, size_t n, uint64_t now_ns, Signal *mapped, Signal *source = nullptr,
             Trace *traces = nullptr);

    // Calibration records each target's source (combined, before mapping) while it runs.
    void calibrate_begin(const std::vector<std::string> &targets);   // An empty list means all mapped targets.
    struct CalibrationResult {
        std::string target;
        float min = 0, max = 0;
        uint64_t samples = 0;
        // Percentiles of the recorded values (a blink or a glitch does not move p5 / p95 like it moves min / max).
        float p5 = 0, p20 = 0, p50 = 0, p80 = 0, p95 = 0;
    };
    std::vector<CalibrationResult> calibration() const;
    // Stops the calibration and, if apply is set, writes in_min / in_max of each target that saw enough range: p5 and
    // p95 (min and max for fewer than 20 samples).
    std::vector<CalibrationResult> calibrate_end(bool apply);
    bool calibrating() const { return calibrating_; }

private:
    struct State;
    struct Plan;
    Profile profile_;
    std::map<std::string, std::shared_ptr<State>> state_;   // The filter state per target.
    struct LinkState;
    std::unique_ptr<LinkState> link_;
    void link_eyes(Signal *mapped, Trace *traces, uint64_t now_ns);
    struct CalibAcc {
        CalibrationResult r;
        std::vector<float> samples;   // Thinned to every stride-th value when full, so long runs stay bounded.
        uint32_t stride = 1, skip = 0;
    };
    bool calibrating_ = false;
    std::map<std::string, CalibAcc> calib_;
    std::unique_ptr<Plan> plan_;
    bool dirty_ = true;          // The profile or the calibration targets changed since the plan was made.
};

// Runs an Engine on its own thread: it waits for raw updates and writes the mapped values. The debug data (the source
// and trace of each output) is only computed while someone asked for it in the last few seconds (the web UI polls
// debug()), so with the web UI off or unwatched an update is just the compiled mapping.
class RemapStage {
public:
    RemapStage(const ExpressionState &raw, ExpressionState &mapped, ThreadSpec spec);
    ~RemapStage();
    void start();
    void stop();

    void set_profile(Profile p);
    Profile profile() const;
    // Changes one ParamMap (or adds it) and returns false with *error for a bad value.
    bool set_param(const ParamMap &p, std::string *error = nullptr);
    bool remove_param(const std::string &target);
    void set_bypass(bool on);

    void calibrate_begin(const std::vector<std::string> &targets);
    std::vector<Engine::CalibrationResult> calibration() const;
    std::vector<Engine::CalibrationResult> calibrate_end(bool apply);
    bool calibrating() const;

    struct Debug {
        uint64_t seq = 0;
        uint64_t t_ns = 0;
        std::vector<Engine::Output> outputs;
    };
    // The latest Output list. It turns on the debug data for a few seconds, so the first call after a pause may
    // return an older list (or an empty one), and the next ones are current.
    Debug debug() const;
    uint64_t updates() const { return updates_; }
    bool debug_active() const;   // True while the debug data is computed.

private:
    void run();
    const ExpressionState &raw_;
    ExpressionState &mapped_;
    std::unique_ptr<ThreadSpec> spec_;
    mutable std::mutex mutex_;
    Engine engine_;
    // The plan's outputs, written by run() under mutex_; debug() builds the Output list from them.
    std::vector<std::string> names_;
    std::vector<uint8_t> has_map_;
    std::vector<Signal> source_, mapped_v_;
    std::vector<Trace> traces_;
    uint64_t debug_seq_ = 0, debug_t_ns_ = 0;
    bool debug_valid_ = false;
    mutable std::atomic<uint64_t> debug_wanted_ns_{0};
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> updates_{0};
};

// Saves profiles as <dir>/<name>.json and remembers the active one in <dir>/active.txt.
class ProfileStore {
public:
    explicit ProfileStore(std::filesystem::path dir);
    std::vector<std::string> list() const;
    std::optional<Profile> load(const std::string &name, std::string *error = nullptr) const;
    bool save(const Profile &p, std::string *error = nullptr) const;
    bool remove(const std::string &name) const;
    std::string active() const;                  // "default" if none is set.
    bool set_active(const std::string &name) const;
    static bool valid_name(const std::string &name);   // [A-Za-z0-9 _.-], 1..64 chars, not starting with '.'.
    const std::filesystem::path &dir() const { return dir_; }

private:
    std::filesystem::path dir_;
};

}
