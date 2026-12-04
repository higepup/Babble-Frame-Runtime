#pragma once

#include "train/eye_calib.h"
#include "ui/canvas.h"
#include "ui/font.h"

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>

namespace babble {

class SteamVrClient;

namespace ui {

// The dot of the eye calibration (train::EyeCalibrator): two head-locked SteamVR overlays, a small dot that moves to
// the target direction at distance_m, and a line of text under the dots. They draw over other overlays (the dashboard
// as well), so the dot shows wherever the user looks.
class GazeTargetOverlay {
public:
    GazeTargetOverlay(SteamVrClient &vr, const std::filesystem::path &fonts_dir, double distance_m);
    ~GazeTargetOverlay();
    // Thread safe: the calibrator's thread calls it about 30 times a second.
    void show(const train::GazeTarget &t);

private:
    bool ensure();   // Creates the overlays for the current SteamVR connection; call with mu_ held.
    void draw_dot(bool recording);
    void draw_text(const std::string &text);

    SteamVrClient &vr_;
    double distance_m_;
    Font font_;
    std::mutex mu_;
    uint64_t connection_ = 0;
    uint64_t dot_ = 0, text_ = 0;
    bool shown_ = false;
    int dot_state_ = -1;       // The drawn dot: 0 normal, 1 recording.
    std::string text_drawn_;
    bool text_valid_ = false;
    Canvas dot_canvas_{128, 128};
    Canvas text_canvas_{1200, 120};
};

}
}
