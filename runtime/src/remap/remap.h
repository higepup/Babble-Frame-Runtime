#pragma once

// Remapping of tracked values between the pipelines and the outputs.
//
//   pipelines -> raw ExpressionState -> RemapStage (Engine) -> mapped ExpressionState -> sinks (OSC, VRCFT, ...)
//
// Each output signal can have a ParamMap. A signal without a ParamMap passes through unchanged, and internal signals
// (names that start with '_') always pass through unchanged.
//
// The order of the steps for one value, which Trace records for the debug views:
//   1. source     read `source` (default: the target name), or combine `source` and `source_b`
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

struct ParamMap {
    std::string target;             // The output signal name, which is the key of the map.
    std::string source;             // The input signal, or "" for the target name.
    std::string source_b;           // A second input for `combine`.
    Combine combine = Combine::None;

    bool enabled = true;            // False passes the source value through unchanged.
    bool mute = false;              // True always outputs mute_value.
    float mute_value = 0;

    float in_min = 0, in_max = 1;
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
    float combine_weight = 0.5f;       // The weight of source_b for Combine::Average (0.5 = plain average).
    float center_deadzone = 0;         // A deadzone around the normalized middle (0.5), for signed signals, 0..0.45.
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

struct Profile {
    std::string name = "default";
    bool bypass = false;                    // True passes every value through unchanged.
    std::vector<ParamMap> params;           // At most one entry per target.
    std::vector<std::string> hidden;        // Output signals that are dropped (not sent to any sink).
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
class Engine {
public:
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
    // ParamMap target that is not a raw signal (a virtual output made from other sources).
    void process(const ExpressionState::Snapshot &raw, uint64_t now_ns, std::vector<Output> &out);
    void reset_filters();

    // Calibration records the raw min and max of each target's source while it runs.
    void calibrate_begin(const std::vector<std::string> &targets);   // An empty list means all mapped targets.
    struct CalibrationResult {
        std::string target;
        float min = 0, max = 0;
        uint64_t samples = 0;
    };
    std::vector<CalibrationResult> calibration() const;
    // Stops the calibration and, if apply is set, writes in_min / in_max of each target that saw enough range.
    std::vector<CalibrationResult> calibrate_end(bool apply);
    bool calibrating() const { return calibrating_; }

private:
    struct State;
    Profile profile_;
    std::map<std::string, std::shared_ptr<State>> state_;   // The filter state per target.
    bool calibrating_ = false;
    std::map<std::string, CalibrationResult> calib_;
};

// Runs an Engine on its own thread: it waits for raw updates and writes the mapped values. It also keeps the latest
// Output list and a short history for the debug views.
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
    Debug debug() const;   // The latest Output list.
    uint64_t updates() const { return updates_; }

private:
    void run();
    const ExpressionState &raw_;
    ExpressionState &mapped_;
    std::unique_ptr<ThreadSpec> spec_;
    mutable std::mutex mutex_;
    Engine engine_;
    Debug debug_;
    std::map<std::string, SignalId> mapped_ids_;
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
