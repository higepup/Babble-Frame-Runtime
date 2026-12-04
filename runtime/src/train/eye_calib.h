#pragma once

// Eye calibration with gaze dots in VR.
//
// A run shows a dot at known directions (a head-locked overlay, see ui::GazeTargetOverlay) and records the raw eye
// signals (before the remap stage) for each:
//   1. gaze      9 dots (the centre, +-20 deg left/right, +-15 deg up/down and the corners). Each eye gets an affine fit
//                of its raw gaze to the real direction of the dot from that eye (the eyes sit +-IPD/2 from the head
//                centre, and the dot is distance_m away).
//   2. check     5 other dots: the mean angle between the gaze and the dot, with the raw gaze ("before") and with the
//                fit ("after"), in degrees, both eyes together.
//   3. lids      close the eyes, open them wide, squint (a beep starts and ends each). The eye pipeline keeps the
//                relaxed-open lid at 1 by itself, so only the extremes are measured: the closed lid (a fraction of
//                open), the widest Widen and the strongest Squint (from its level during the dots).
// The result is a remap::EyeCalibration, saved in the eye calibration library:
//   <data dir>/training/eyes/<id>/calibration.json
//     {"id", "name" (editable), "created" (unix s), "error_before", "error_after" (deg, -1 = not measured),
//      "calibration": remap::EyeCalibration JSON, "points": what each dot measured}
// The owner applies it (RemapStage profile) when the check shows it helps (take_finished()).

#include "remap/remap.h"
#include "state/expression_state.h"

#include <nlohmann/json.hpp>

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace babble::train {

// What the VR overlay shows now.
struct GazeTarget {
    bool show = false;
    float yaw_deg = 0, pitch_deg = 0;   // The dot's direction from the head centre (+yaw right, +pitch up).
    float size = 1;                     // 1 = the full dot; it shrinks to about 0.4 while the dot records.
    bool recording = false;
    std::string text;                   // The instruction under the dot.
    std::string phase;                  // See EyeCalStatus::phase.
    bool operator==(const GazeTarget &) const = default;
};

struct EyeProfileInfo {
    std::string id, name;
    double created = 0;
    float error_before = -1, error_after = -1;   // Mean gaze error in degrees, -1 = not measured.
    bool gaze = false, lids = false;             // What it calibrates.
    bool active = false;
};

struct EyeCalStatus {
    bool available = false;   // False if there are no gaze signals.
    bool running = false;
    // "idle", "waiting" (for the dashboard to close), "ready", "gaze", "check", "closed", "wide", "squint".
    std::string phase = "idle";
    std::string instruction;
    size_t step = 0, steps = 0;   // Progress through the run.
    float left_s = 0;             // Seconds left in this step.
    GazeTarget target;
    std::string message;          // The last result or error.
    bool failed = false;          // The last run was stopped or failed (message says why).
    float last_before = -1, last_after = -1;   // The check of the last run.
    std::vector<EyeProfileInfo> profiles;      // Newest first.
    std::string active;                        // The id in use ("" = none, or not from the library).
};
nlohmann::json to_json(const EyeCalStatus &s);

struct EyeCalDeps {
    const ExpressionState *raw = nullptr;    // The raw values (before the remap stage).
    std::filesystem::path data_dir;          // Profiles go to <data_dir>/training/eyes.
    // The units of the gaze signals (the steamvr_gaze pipeline's "max_deg" and "scaling").
    double max_deg = 45;
    bool tangent = false;
    std::function<double()> ipd;             // The IPD in m (unset or <= 0 = 0.063).
    double distance_m = 2.0;                 // How far the dot is.
    // Called from the run's thread while it runs (about 30 times a second), and with show = false when it ends.
    std::function<void(const GazeTarget &)> show;
    // The run waits (up to wait_s) for this to return false before the first dot, so the dashboard is out of the way.
    std::function<bool()> dashboard_open;
    bool speak = true;                       // Audio cues on the headset (pw-play), from <data_dir>/training/sounds.
    // The timing (shorter in tests).
    double ready_s = 2.5, settle_s = 0.8, hold_s = 1.2, lid_prep_s = 2.5, lid_s = 2.5, wait_s = 20;
};

class EyeCalibrator {
public:
    explicit EyeCalibrator(EyeCalDeps deps);
    ~EyeCalibrator();

    bool start(std::string *error = nullptr);   // Not while one runs, or without gaze signals.
    void stop();                                 // Cancels a run (nothing is saved).
    EyeCalStatus status() const;

    struct Finished {
        std::string id;     // The new library entry.
        bool helps = true;  // The check shows the calibration is better than none (or there was no gaze check).
    };
    // The run that finished since the last call, once.
    std::optional<Finished> take_finished();

    // The library.
    std::vector<EyeProfileInfo> profiles() const;   // Newest first.
    // A library calibration, enabled, with its id.
    std::optional<remap::EyeCalibration> load(const std::string &id, std::string *error = nullptr) const;
    bool rename(const std::string &id, const std::string &name, std::string *error = nullptr);
    bool remove(const std::string &id, std::string *error = nullptr);
    // Called by the owner with the id of the calibration in use ("" = none).
    void set_active(const std::string &id);

    // The fit, for tests: the affine map of raw (x, y) to expected (x, y), each a list of points. Ridge toward the
    // identity keeps it sane with few points. Returns false if the result is implausible.
    static bool fit_gaze(const std::vector<std::array<double, 2>> &raw, const std::vector<std::array<double, 2>> &want,
                         std::array<float, 3> &gx, std::array<float, 3> &gy);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
