#pragma once

// The tuning web UI: a small HTTP/1.1 server that the runtime runs on the headset (default port 8099). Open
// http://<headset-ip>:8099/ in a PC browser, or http://127.0.0.1:8099/ on the headset.
//
// Endpoints (all JSON unless noted; the token, if set, is the "token" query parameter or an "X-Babble-Token" header):
//   GET  /                         the single-page app (embedded static files under /static/...)
//   GET  /api/info                 version, profile, signal counts, uptime, which features exist
//   GET  /api/values               the latest raw + mapped values and traces (RemapStage::Debug)
//   GET  /api/stream?hz=30         Server-Sent Events with the same data as /api/values, at most `hz` per second
//   GET  /api/remap                {"profile": the active profile, "schema": param_schema(), "eye_link_schema",
//                                  "eye_link_default", "eye_link_recommended", "calibrating": bool}
//   PUT  /api/remap                replace the active profile (body: Profile JSON)
//   GET  /api/remap/default?target=X   default_for(X) as JSON (for "reset to default" and new maps)
//   PUT  /api/remap/param          set one ParamMap (body: ParamMap JSON)
//   DELETE /api/remap/param?target=X
//   POST /api/remap/bypass         {"on": bool}
//   GET/PUT /api/remap/eye_link    the profile's EyeLink (left/right linking of lids, widen, squint and gaze)
//   POST /api/remap/preview        {"param": ParamMap, "n": 64} -> the transfer curve [[x, y], ...] for the UI
//   GET  /api/remap/profiles       {"active": name, "profiles": [names]}
//   POST /api/remap/profiles       {"action": "save"|"load"|"delete"|"duplicate", "name": ..., "as": ...}
//   POST /api/remap/calibrate      {"action": "begin"|"end"|"cancel"|"status", "targets": [...]} -> calibration results
//   GET  /api/remap/calibrate      the same as the "status" action
//   GET  /api/osc/layouts          built-in layouts and their mappings per group
//   GET  /api/osc/routes           {"routes", "status", "schema": route_schema()}
//   PUT  /api/osc/routes           replace all routes (body: [Route])
//   GET  /api/osc/monitor          sent / received entries and recent messages
//   POST /api/osc/monitor          {"action": "clear"} | {"action": "listen"|"unlisten", "port": n}
//   POST /api/osc/test             {"host", "port", "address", "value"} sends one message (for testing receivers)
//   GET  /api/camera               the list of camera views that have frames
//   GET  /api/camera/<view>.jpg    the latest frame of a view as JPEG
//   GET  /api/camera/<view>.mjpg   multipart/x-mixed-replace MJPEG stream (?fps=15)
//   GET  /api/stats                StatsRegistry::render() as text
//   GET  /api/logs?n=200           recent log lines, if the runtime gives a log source
//   GET  /api/settings             a list of live settings (id, label, value, options) from the runtime
//   POST /api/settings             {"id": "/pipelines/eye/combine_widen", "value": ...} -> applies a live setting
//   GET  /api/models               the custom face models in models_dir, ONNX Runtime availability and the face
//                                  pipeline's model status (select one with /api/settings: /pipelines/face/...)
//   GET  /api/train                personal face training status (steps, recording phase, training progress, routine)
//   POST /api/train                {"action": "record_all" | "record:<id>,<id>" | "forget:<id>" | "stop" | "train_correction" |
//                                  "train_and_use_correction" | "use_correction" | "remove_correction" | "train_model" |
//                                  "cancel_model" | "use_model[:<model id>]" | "use_builtin_model" |
//                                  "open_set:<name>" | "new_set:<name>" | "copy_set:<name>" | "rename_set:<name>" |
//                                  "delete_set:<name>" | "rename_model:<id>:<name>" | "delete_model:<id>"}
//                                 (an empty set name picks a dated one)
//   GET  /api/eyecal               eye calibration status (the run, the dot, the last check, the calibration library)
//   POST /api/eyecal               {"action": "eye_calibrate" | "eye_stop" | "eye_use[:<id>]" | "eye_off" |
//                                  "eye_rename:<id>:<name>" | "eye_delete:<id>"}
//
// Errors are JSON {"error": "..."}: 404 for an unknown endpoint, 503 when the runtime did not give the dependency
// (the UI then hides the feature), 400 for a bad body, 401 for a missing or wrong token. Static files need no token.
//
// The values format (/api/values and each /api/stream event) uses parallel arrays to stay small at 30 Hz:
//   {"seq", "t_ns", "names": [...], "raw": [...], "mapped": [...], "has_map": [0|1...], "trace": [[8 floats]...],
//    "calibrating": bool}
// The stream sends "names" only in the first event and when the list changes; the other events omit it.

#include "core/threading.h"
#include "sink/sink.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace babble {
class ExpressionState;
class StatsRegistry;
namespace remap {
class RemapStage;
class ProfileStore;
}
namespace oscr {
class RouterSink;
class Monitor;
}
}

namespace babble::web {

// A frame tap that keeps the newest frame of each camera view and encodes JPEGs on demand (at most preview_fps per
// view). Views: "face" (the USB tracker, or "face_l"/"face_r" for a stereo mouth pair), "eye_l", "eye_r".
// offer_frames() copies the pixels (cropped and scaled down to max_size) only while a viewer asked for the view in
// the last 3 s and at most fps times per second, and never keeps a frame buffer, so a pipeline thread only pays a
// small memcpy now and then and the frame pools never run short.
class PreviewTap : public ISink {
public:
    explicit PreviewTap(const nlohmann::json &cfg);   // {"fps": 15, "quality": 75, "max_size": 400}
    bool start() override { return true; }
    void stop() override {}
    bool wants_frames() const override { return true; }
    void offer_frames(const std::string &source, const StereoFrame &frames) override;

    // Feeds a frame directly (the host simulator uses this). The pixels are copied.
    void offer_gray(const std::string &view, const uint8_t *data, uint32_t w, uint32_t h, uint32_t stride);

    std::vector<std::string> views() const;
    // Returns false if the view has no frame. Encodes at most once per new frame; `seq` changes with each new frame.
    bool jpeg(const std::string &view, std::vector<uint8_t> *out, uint64_t *seq = nullptr);
    int fps() const { return fps_; }

private:
    struct View;
    View &view(const std::string &name);
    int fps_ = 15, quality_ = 75, max_size_ = 400;
    mutable std::mutex mutex_;
    std::map<std::string, std::shared_ptr<View>> views_;
};

// What the web UI can reach in the runtime. Every pointer can be null, and the UI hides what is missing.
struct WebDeps {
    const ExpressionState *raw = nullptr;
    const ExpressionState *mapped = nullptr;
    remap::RemapStage *remap = nullptr;
    remap::ProfileStore *profiles = nullptr;
    oscr::RouterSink *router = nullptr;
    oscr::Monitor *monitor = nullptr;
    PreviewTap *preview = nullptr;
    StatsRegistry *stats = nullptr;
    std::string version, profile;
    // Live settings: list returns [{"id","label","hint","value","options","labels"}...]; apply returns "" or an error.
    std::function<nlohmann::json()> list_settings;
    std::function<std::string(const std::string &id, const nlohmann::json &value)> apply_setting;
    std::function<std::vector<std::string>(size_t n)> recent_logs;
    std::function<nlohmann::json()> runtime_status;   // Extra fields for /api/info (sources, pipelines, rates).
    std::filesystem::path models_dir;   // Custom face models for /api/models ("" = no model list).
    // Personal face training (train::Trainer): its status JSON (with "routine"), and an action as on the dashboard's
    // Train page, which the runtime queues for its main loop. Unset = no training.
    std::function<nlohmann::json()> train_status;
    std::function<std::string(const std::string &action)> train_action;
    // The eye calibration (train::EyeCalibrator) status JSON; its actions ("eye_...") go through train_action.
    std::function<nlohmann::json()> eyecal_status;
};

struct WebOptions {
    std::string bind = "127.0.0.1";   // Only the headset itself (use an SSH tunnel); "0.0.0.0" = every network.
    int port = 8099;
    std::string token;            // "" = no token.
    int max_clients = 16;
    std::string static_dir;       // If set, serve files from here instead of the embedded copy (for UI development).
};
WebOptions web_options(const nlohmann::json &cfg);   // From config["web"].

class WebUi {
public:
    WebUi(WebOptions opt, WebDeps deps, ThreadSpec spec);
    ~WebUi();
    bool start(std::string *error = nullptr);
    void stop();
    int port() const;   // The bound port (useful when the option is 0).

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
