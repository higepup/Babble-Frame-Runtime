// Host simulator: fake eye and face tracking values and camera frames, run through the remap stage, the OSC router
// and the tuning web UI, so the UI can be developed and tried on a PC.
//
//   babble_sim [--port 8099] [--bind 127.0.0.1] [--static-dir runtime/web] [--config-dir DIR] [--osc-host 127.0.0.1]
//              [--token T] [--listen 9001]
#include "core/clock.h"
#include "core/log.h"
#include "core/metrics.h"
#include "core/threading.h"
#include "osc_router/osc_router.h"
#include "model/face_shapes.h"
#include "remap/remap.h"
#include "train/eye_calib.h"
#include "train/trainer.h"
#include "state/expression_state.h"
#include "web/web_ui.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace babble;
using json = nlohmann::json;

const log::Logger LOG("sim");
std::atomic<bool> g_stop{false};

void on_signal(int) { g_stop = true; }

constexpr const char *kFace[] = {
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
constexpr const char *kEye[] = {
    "LeftEyeX",  "LeftEyeY",  "LeftEyeLid",  "LeftEyeWiden",  "LeftEyeSquint",  "LeftEyeDilation",
    "RightEyeX", "RightEyeY", "RightEyeLid", "RightEyeWiden", "RightEyeSquint", "RightEyeDilation",
    "_LeftEyeLidRaw", "_RightEyeLidRaw",
};

// Live settings that the UI can change.
struct SimSettings {
    std::mutex mutex;
    double speed = 1.0;
    bool talking = true, blinking = true;
    double noise = 0.02;
};

// Smooth pseudo-random motion: a sum of sines with random phases.
struct Wobble {
    double f[3], p[3];
    explicit Wobble(std::mt19937 &rng) {
        std::uniform_real_distribution<double> fd(0.05, 0.6), pd(0, 6.283);
        for (int i = 0; i < 3; i++) {
            f[i] = fd(rng);
            p[i] = pd(rng);
        }
    }
    double operator()(double t) const {   // Roughly 0..1.
        return 0.5 + (std::sin(t * f[0] * 6.283 + p[0]) + std::sin(t * f[1] * 6.283 + p[1]) * 0.6 +
                      std::sin(t * f[2] * 6.283 + p[2]) * 0.3) / 3.8;
    }
};

class Face {
public:
    explicit Face(std::mt19937 &rng) : rng_(rng) {
        for (size_t i = 0; i < std::size(kFace); i++)
            wobble_.emplace_back(rng_);
    }

    // Advances the model by dt seconds and writes all values.
    void step(double t, double dt, const SimSettings &s, std::map<std::string, float> &out) {
        std::uniform_real_distribution<double> u(0, 1);
        std::normal_distribution<double> n(0, 1);
        // Blinks.
        if (s.blinking && t >= next_blink_) {
            blink_t_ = t;
            next_blink_ = t + 1.5 + u(rng_) * 4.5;
        }
        const double bp = (t - blink_t_) / 0.16;
        const double blink = bp >= 0 && bp < 1 ? std::sin(bp * 3.14159) : 0;
        // Saccades to a new gaze target.
        if (t >= next_saccade_) {
            gx_target_ = (u(rng_) - 0.5) * 1.2;
            gy_target_ = (u(rng_) - 0.5) * 0.8;
            next_saccade_ = t + 0.4 + u(rng_) * 2.0;
        }
        const double k = 1 - std::exp(-dt * 25);
        gx_ += (gx_target_ - gx_) * k;
        gy_ += (gy_target_ - gy_) * k;
        // Talking in bursts with syllables at about 4 Hz.
        if (t >= next_talk_switch_) {
            talking_ = s.talking && u(rng_) < 0.6;
            next_talk_switch_ = t + 1.5 + u(rng_) * 3.5;
        }
        talk_env_ += ((talking_ ? 1.0 : 0.0) - talk_env_) * (1 - std::exp(-dt * 4));
        const double syll = std::pow(std::abs(std::sin(t * 12.5 + std::sin(t * 3.1) * 2)), 1.5);
        // Smiles come in episodes.
        if (t >= next_smile_switch_) {
            smile_target_ = u(rng_) < 0.4 ? 0.5 + u(rng_) * 0.5 : u(rng_) * 0.15;
            next_smile_switch_ = t + 2 + u(rng_) * 5;
        }
        smile_ += (smile_target_ - smile_) * (1 - std::exp(-dt * 3));
        surprise_ = std::max(0.0, surprise_ - dt * 0.8);
        if (u(rng_) < dt * 0.05)
            surprise_ = 1;

        auto noise = [&] { return n(rng_) * s.noise; };
        auto clamp01 = [](double v) { return float(std::clamp(v, 0.0, 1.0)); };
        for (size_t i = 0; i < std::size(kFace); i++)
            out[kFace[i]] = clamp01(std::pow(wobble_[i](t), 3) * 0.12 + noise() * 0.5);
        const double jaw = talk_env_ * syll * 0.65 + surprise_ * 0.3;
        out["jawOpen"] = clamp01(jaw + noise());
        out["mouthClose"] = clamp01(talk_env_ * (1 - syll) * 0.25 + noise() * 0.5);
        out["mouthSmileLeft"] = clamp01(smile_ + noise());
        out["mouthSmileRight"] = clamp01(smile_ * 0.9 + noise());
        out["mouthStretchLeft"] = clamp01(smile_ * 0.3 + noise() * 0.5);
        out["mouthStretchRight"] = clamp01(smile_ * 0.3 + noise() * 0.5);
        out["cheekPuffLeft"] = out["cheekPuffRight"] = clamp01(std::pow(wobble_[0](t * 0.5), 8) * 1.5);
        out["mouthFunnel"] = clamp01(talk_env_ * std::pow(std::abs(std::sin(t * 3.7)), 6) * 0.6 + noise() * 0.5);
        out["mouthPucker"] = clamp01(talk_env_ * std::pow(std::abs(std::sin(t * 2.3)), 8) * 0.5 + noise() * 0.5);
        out["mouthLowerDownLeft"] = out["mouthLowerDownRight"] = clamp01(jaw * 0.4 + noise() * 0.5);
        out["mouthUpperUpLeft"] = out["mouthUpperUpRight"] = clamp01(jaw * 0.2 + smile_ * 0.2 + noise() * 0.5);
        out["tongueOut"] = clamp01(std::pow(wobble_[5](t * 0.3), 12) * 2);

        // Eyes.
        const double open = 0.78 + surprise_ * 0.2 - smile_ * 0.15;
        const double lid = std::clamp(open * (1 - blink), 0.0, 1.0);
        for (int e = 0; e < 2; e++) {
            const std::string side = e == 0 ? "Left" : "Right";
            const double verg = e == 0 ? 0.03 : -0.03;
            out[side + "EyeX"] = float(std::clamp(gx_ + verg + noise() * 0.5, -1.0, 1.0));
            out[side + "EyeY"] = float(std::clamp(gy_ + noise() * 0.5, -1.0, 1.0));
            out[side + "EyeLid"] = clamp01(lid + noise() * 0.5);
            out["_" + side + "EyeLidRaw"] = clamp01(lid * 0.9 + 0.05 + noise() * 2);
            out[side + "EyeWiden"] = clamp01(surprise_ * 0.8 + noise() * 0.3);
            out[side + "EyeSquint"] = clamp01(smile_ * 0.5 + noise() * 0.3);
            out[side + "EyeDilation"] = clamp01(0.5 + 0.15 * std::sin(t * 0.21) + noise() * 0.2);
        }
    }

private:
    std::mt19937 &rng_;
    std::vector<Wobble> wobble_;
    double next_blink_ = 1, blink_t_ = -10, next_saccade_ = 0, gx_ = 0, gy_ = 0, gx_target_ = 0, gy_target_ = 0;
    double next_talk_switch_ = 0, talk_env_ = 0, next_smile_switch_ = 0, smile_ = 0, smile_target_ = 0;
    double surprise_ = 0;
    bool talking_ = false;
};

// Draws a fake IR eye image: a gradient, the eye opening, the iris and the pupil at the gaze position.
void draw_eye(std::vector<uint8_t> &img, int w, int h, float gx, float gy, float lid, float dilation, uint32_t seed) {
    std::minstd_rand r(seed);
    const double cx = w / 2.0, cy = h / 2.0;
    const double ex = w * 0.38, ey = h * 0.26 * std::max(0.02f, lid);
    const double px = cx + gx * w * 0.22, py = cy - gy * h * 0.16;
    const double iris = w * 0.13, pupil = iris * (0.3 + 0.4 * dilation);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double v = 60 + 50.0 * y / h + 20.0 * x / w;                         // Skin.
            const double dx = (x - cx) / ex, dy = (y - cy) / ey;
            if (dx * dx + dy * dy < 1) {
                v = 200;                                                        // Sclera.
                const double d = std::hypot(x - px, y - py);
                if (d < iris)
                    v = 110 - 30 * d / iris;
                if (d < pupil)
                    v = 15;
                if (std::hypot(x - px + pupil * 0.4, y - py + pupil * 0.4) < pupil * 0.25)
                    v = 250;                                                    // The glint.
            } else if (std::abs(dx * dx + dy * dy - 1) < 0.08) {
                v = 40;                                                         // Lash line.
            }
            v += int(r() % 9) - 4;
            img[size_t(y) * w + x] = uint8_t(std::clamp(v, 0.0, 255.0));
        }
}

// Draws a fake lower-face image: a chin gradient and a mouth that opens and smiles.
void draw_face(std::vector<uint8_t> &img, int w, int h, float jaw, float smile_l, float smile_r, float pucker,
               uint32_t seed) {
    std::minstd_rand r(seed);
    const double cx = w / 2.0, cy = h * 0.45;
    const double mw = w * (0.22 + 0.08 * (smile_l + smile_r) - 0.08 * pucker), mh = h * (0.02 + 0.22 * jaw);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const double dc = std::hypot((x - cx) / (w * 0.6), (y - h * 0.4) / (h * 0.7));
            double v = 170 - 90 * dc;
            const double t = (x - cx) / mw;
            if (std::abs(t) < 1) {
                const double side = t < 0 ? smile_l : smile_r;
                const double curve = -side * 0.12 * h * t * t;   // Smiling lifts the corners.
                const double half = mh * std::sqrt(1 - t * t) + 2;
                const double dy = y - (cy + curve);
                if (std::abs(dy) < half)
                    v = jaw > 0.1 && std::abs(dy) < half - 3 ? 25 : 90;
            }
            v += int(r() % 11) - 5;
            img[size_t(y) * w + x] = uint8_t(std::clamp(v, 0.0, 255.0));
        }
}

json demo_profile() {
    remap::Profile p;
    p.name = "default";
    auto jaw = remap::default_for("jawOpen");
    jaw.curve = remap::Curve::Gamma;
    jaw.curve_amount = 0.8f;
    jaw.gain = 1.2f;
    auto lid = remap::default_for("LeftEyeLid");
    lid.deadzone = 0.1f;
    lid.ceiling = 0.85f;
    lid.smoothing = remap::Smoothing::Ema;
    lid.ema_alpha = 0.6f;
    auto smile = remap::default_for("mouthSmileLeft");
    smile.curve = remap::Curve::Points;
    smile.points = {{0.3f, 0.1f}, {0.7f, 0.9f}};
    p.params = {jaw, lid, smile};
    return remap::to_json(p);
}

}

int main(int argc, char **argv) {
    web::WebOptions opt;
    opt.port = 8099;
    std::string config_dir = (std::filesystem::temp_directory_path() / "babble_sim").string();
    std::string osc_host = "127.0.0.1";
    int listen_port = 9001;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--port")
            opt.port = std::atoi(next().c_str());
        else if (a == "--bind")
            opt.bind = next();
        else if (a == "--static-dir")
            opt.static_dir = next();
        else if (a == "--config-dir")
            config_dir = next();
        else if (a == "--osc-host")
            osc_host = next();
        else if (a == "--token")
            opt.token = next();
        else if (a == "--listen")
            listen_port = std::atoi(next().c_str());
        else {
            std::fprintf(stderr,
                         "usage: babble_sim [--port N] [--bind ADDR] [--static-dir DIR] [--config-dir DIR] "
                         "[--osc-host IP] [--token T] [--listen UDP_PORT|0]\n");
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
    log::mirror_stderr(true);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    ExpressionState raw, mapped;
    std::vector<std::pair<std::string, SignalId>> ids;
    for (const char *n : kEye)
        ids.emplace_back(n, raw.add_signal(n));
    for (const char *n : kFace)
        ids.emplace_back(n, raw.add_signal(n));

    StatsRegistry stats;
    RateStat sim_rate, frame_rate;
    stats.add("sim.values_per_s", &sim_rate);
    stats.add("sim.frames_per_s", &frame_rate);

    // Remapping with a profile store in the config dir.
    remap::ProfileStore store(std::filesystem::path(config_dir) / "remap");
    remap::RemapStage stage(raw, mapped, ThreadSpec{"bbl-remap", {}, 0});
    {
        std::string err;
        auto prof = store.load(store.active(), &err);
        if (!prof) {
            prof = remap::profile_from_json(demo_profile());
            store.save(*prof);
            store.set_active(prof->name);
        }
        stage.set_profile(*prof);
    }
    stage.start();

    // OSC routes: VRChat face and eye on 9000, a disabled plain OSC route, and an echo route to the monitor port so the
    // OSC page shows addresses that are both sent and received.
    json routes = json::array();
    routes.push_back({{"id", "vrchat_face"}, {"label", "VRChat face"}, {"host", osc_host}, {"port", 9000},
                      {"group", "face"}, {"layout", "vrcft_v2"}});
    routes.push_back({{"id", "vrchat_eye"}, {"label", "VRChat eye"}, {"host", osc_host}, {"port", 9000},
                      {"group", "eye"}, {"layout", "etvr"}});
    routes.push_back({{"id", "resonite"}, {"label", "Plain OSC (in-world receivers)"}, {"enabled", false}, {"host", osc_host},
                      {"port", 9015}, {"layout", "resonite"}});
    if (listen_port > 0)
        routes.push_back({{"id", "echo"}, {"label", "Loopback echo"}, {"host", "127.0.0.1"}, {"port", listen_port},
                          {"group", "eye"}, {"layout", "etvr"}, {"max_rate_hz", 10},
                          {"custom", {{{"address", "/avatar/parameters/Custom/Smile"}, {"expr", "mouthSmileLeft"}}}}});
    const json threads = json::object();
    oscr::RouterSink router({{"type", "osc_router"}, {"routes", routes}},
                            SinkDeps{"osc_router", threads, mapped, stats});
    router.start();
    if (listen_port > 0) {
        std::string err;
        if (!oscr::monitor().listen(listen_port, &err))
            LOG.warn("monitor: %s", err.c_str());
    }

    web::PreviewTap preview({{"fps", 15}, {"quality", 75}, {"max_size", 400}});
    SimSettings settings;

    web::WebDeps deps;
    deps.raw = &raw;
    deps.mapped = &mapped;
    deps.remap = &stage;
    deps.profiles = &store;
    deps.router = &router;
    deps.monitor = &oscr::monitor();
    deps.preview = &preview;
    deps.stats = &stats;
    deps.version = "sim";
    deps.profile = "host-sim";
    deps.list_settings = [&settings] {
        std::lock_guard lock(settings.mutex);
        return json::array({
            {{"id", "/sim/speed"}, {"label", "Motion speed"}, {"hint", "Time scale of the fake face"},
             {"value", settings.speed}, {"options", {0.25, 0.5, 1.0, 2.0}}, {"labels", {"0.25x", "0.5x", "1x", "2x"}}},
            {{"id", "/sim/talking"}, {"label", "Talking"}, {"hint", "Jaw and mouth motion bursts"},
             {"value", settings.talking}, {"options", {false, true}}, {"labels", {"Off", "On"}}},
            {{"id", "/sim/blinking"}, {"label", "Blinking"}, {"value", settings.blinking},
             {"options", {false, true}}, {"labels", {"Off", "On"}}},
            {{"id", "/sim/noise"}, {"label", "Noise"}, {"hint", "Gaussian noise on every value"},
             {"value", settings.noise}, {"options", {0.0, 0.01, 0.02, 0.05, 0.1}}},
        });
    };
    deps.apply_setting = [&settings](const std::string &id, const json &v) -> std::string {
        std::lock_guard lock(settings.mutex);
        if (id == "/sim/speed" && v.is_number())
            settings.speed = std::clamp(v.get<double>(), 0.05, 5.0);
        else if (id == "/sim/talking" && v.is_boolean())
            settings.talking = v.get<bool>();
        else if (id == "/sim/blinking" && v.is_boolean())
            settings.blinking = v.get<bool>();
        else if (id == "/sim/noise" && v.is_number())
            settings.noise = std::clamp(v.get<double>(), 0.0, 0.5);
        else
            return "unknown setting or bad value: " + id;
        LOG.info("setting %s = %s", id.c_str(), v.dump().c_str());
        return "";
    };
    deps.recent_logs = [](size_t n) { return log::recent(n); };
    const uint64_t t0 = mono_ns();
    deps.runtime_status = [&] {
        return json{{"simulator", true},
                    {"remap_updates", stage.updates()},
                    {"sources", {{"eye", "simulated"}, {"face", "simulated"}}}};
    };

    // Personal face training: the fake face follows the prompts at half strength, like a model that under-reacts,
    // so the correction has something to learn. BABBLE_SIM_PYTHON = a Python with torch enables the model trainer.
    train::TrainerDeps tdeps;
    tdeps.raw = &raw;
    tdeps.data_dir = std::filesystem::path(config_dir) / "data";
    tdeps.script = std::filesystem::path("tools/train/train_face.py");
    tdeps.python = getenv("BABBLE_SIM_PYTHON") ? getenv("BABBLE_SIM_PYTHON") : "";
    tdeps.models_dir = std::filesystem::path(config_dir) / "models";
    tdeps.speak = false;
    tdeps.base_model = [] { return std::string("builtin:simulated face"); };
    train::Trainer trainer(tdeps);
    trainer.open_set("");
    deps.train_status = [&trainer] {
        json j = train::to_json(trainer.status());
        j["routine"] = train::to_json(trainer.routine());
        return j;
    };
    // The eye calibration: while it runs, the simulated eyes look at its dot through a tracker that is a few degrees off.
    struct DotView {
        std::mutex mu;
        train::GazeTarget t;
    } dot_view;
    train::EyeCalDeps edeps;
    edeps.raw = &raw;
    edeps.data_dir = tdeps.data_dir;
    edeps.speak = false;
    edeps.show = [&dot_view](const train::GazeTarget &t) {
        std::lock_guard lock(dot_view.mu);
        dot_view.t = t;
    };
    train::EyeCalibrator eyecal(edeps);
    const auto set_eye = [&stage, &eyecal](std::optional<remap::EyeCalibration> c) {
        remap::Profile p = stage.profile();
        if (c)
            p.eye_calibration = *c;
        else
            p.eye_calibration.enabled = false;
        stage.set_profile(p);
        eyecal.set_active(c ? c->id : std::string());
    };
    deps.eyecal_status = [&eyecal] { return train::to_json(eyecal.status()); };
    deps.train_action = [&trainer, &stage, &eyecal, &set_eye](const std::string &a) -> std::string {
        std::string err;
        if (a.rfind("eye_", 0) == 0) {
            const size_t colon = a.find(':');
            const std::string verb = a.substr(0, colon), arg = colon == std::string::npos ? "" : a.substr(colon + 1);
            bool ok = true;
            if (verb == "eye_calibrate") {
                ok = eyecal.start(&err);
            } else if (verb == "eye_stop") {
                eyecal.stop();
            } else if (verb == "eye_use") {
                const auto list = eyecal.profiles();
                const std::string id = !arg.empty() ? arg : list.empty() ? "" : list.front().id;
                auto c = eyecal.load(id, &err);
                ok = c.has_value();
                if (c)
                    set_eye(c);
            } else if (verb == "eye_off") {
                set_eye(std::nullopt);
            } else if (verb == "eye_rename") {
                const size_t c2 = arg.find(':');
                ok = c2 != std::string::npos && eyecal.rename(arg.substr(0, c2), arg.substr(c2 + 1), &err);
            } else if (verb == "eye_delete") {
                if (stage.profile().eye_calibration.enabled && stage.profile().eye_calibration.id == arg)
                    set_eye(std::nullopt);
                ok = eyecal.remove(arg, &err);
            } else {
                return "unknown eye calibration action " + a;
            }
            return ok ? std::string() : err;
        }
        const auto split = [](std::string s) {
            std::vector<std::string> out;
            for (size_t p; (p = s.find(',')) != std::string::npos; s.erase(0, p + 1))
                out.push_back(s.substr(0, p));
            if (!s.empty())
                out.push_back(s);
            return out;
        };
        const auto set_corr = [&](std::optional<remap::FaceCorrection> c) {
            remap::Profile p = stage.profile();
            if (c)
                p.correction = *c;
            else
                p.correction.enabled = false;
            stage.set_profile(p);
            trainer.set_correction_active(c.has_value(), c ? c->model : std::string());
        };
        const auto use_corr = [&](const std::string &id) {
            const auto j = id.empty() ? std::nullopt : trainer.load_correction(id, &err);
            if (!j && err.empty())
                err = "train a correction first";
            if (j)
                set_corr(remap::face_correction_from_json(*j));
            return j.has_value();
        };
        const size_t colon = a.find(':');
        const std::string verb = a.substr(0, colon), arg = colon == std::string::npos ? "" : a.substr(colon + 1);
        bool ok = true;
        if (verb == "record_all")
            ok = trainer.record_all(&err);
        else if (verb == "record_missing")
            ok = trainer.record_missing(&err);
        else if (verb == "record")
            ok = trainer.record(split(arg), &err);
        else if (verb == "stop")
            trainer.stop_recording();
        else if (verb == "forget")
            for (const auto &id : split(arg))
                trainer.forget(id);
        else if (verb == "open_set")
            ok = trainer.open_set(arg, &err);
        else if (verb == "new_set")
            ok = trainer.create_set(arg, &err);
        else if (verb == "copy_set")
            ok = trainer.copy_set(arg, &err);
        else if (verb == "rename_set")
            ok = trainer.rename_set(arg, &err);
        else if (verb == "delete_set")
            ok = trainer.delete_set(arg, &err);
        else if (verb == "train_correction" || verb == "train_and_use_correction") {
            auto t = trainer.train_correction(&err);
            ok = t.has_value();
            if (ok && verb != "train_correction")
                set_corr(remap::face_correction_from_json(t->correction));
        } else if (verb == "use_correction")
            ok = use_corr(trainer.latest_model("correction"));
        else if (verb == "use_model" && !arg.empty() && trainer.model(arg) && trainer.model(arg)->kind == "correction")
            ok = use_corr(arg);
        else if (verb == "remove_correction")
            set_corr(std::nullopt);
        else if (verb == "train_model")
            ok = trainer.train_cnn(3, &err);
        else if (verb == "cancel_model")
            trainer.cancel_cnn();
        else if (verb == "rename_model") {
            const size_t c2 = arg.find(':');
            ok = c2 != std::string::npos && trainer.rename_model(arg.substr(0, c2), arg.substr(c2 + 1), &err);
        } else if (verb == "delete_model") {
            if (stage.profile().correction.enabled && stage.profile().correction.model == arg)
                set_corr(std::nullopt);
            ok = trainer.delete_model(arg, &err);
        } else
            return "not in the simulator: " + a;
        return ok ? std::string() : err;
    };

    web::WebUi ui(opt, deps, ThreadSpec{"bbl-web", {}, 0});
    std::string err;
    if (!ui.start(&err)) {
        std::fprintf(stderr, "web UI: %s\n", err.c_str());
        router.stop();
        stage.stop();
        return 1;
    }
    LOG.info("simulator running: open http://localhost:%d/  (profiles in %s, OSC to %s)", ui.port(),
             config_dir.c_str(), osc_host.c_str());

    std::mt19937 rng(1234);
    Face face(rng);
    std::map<std::string, float> values;
    std::vector<std::pair<SignalId, Signal>> batch;
    std::vector<uint8_t> eye_img(256 * 256), face_img(320 * 240);
    double sim_t = 0;
    uint64_t last = mono_ns(), tick = 0;
    const uint64_t period = 1'000'000'000ull / 90;
    uint64_t next = last;
    while (!g_stop) {
        next += period;
        const uint64_t now = mono_ns();
        if (next < now)
            next = now;
        sleep_ns(next - now);
        const uint64_t t = mono_ns();
        const double dt = double(t - last) / 1e9;
        last = t;
        double speed;
        {
            std::lock_guard lock(settings.mutex);
            speed = settings.speed;
            sim_t += dt * speed;
            face.step(sim_t, dt * speed, settings, values);
        }
        // While a training step records, the face does what the prompt asks, at half strength.
        if (const train::Status ts = trainer.status(); ts.phase != train::Status::Phase::Idle) {
            for (const auto &s : trainer.routine().steps)
                if (s.id == ts.step_id) {
                    for (const char *shape : face::kShapes)
                        values[shape] = 0.0f;
                    for (const auto &[shape, v] : s.targets)
                        values[shape] = 0.5f * ts.label * v;
                }
        }
        // During the eye calibration the eyes follow its dot: raw = (true - offset) / gain, a different error per eye.
        train::GazeTarget dot;
        {
            std::lock_guard lock(dot_view.mu);
            dot = dot_view.t;
        }
        if (dot.show) {
            static const double err[2][4] = {{1.2, 0.05, 0.85, -0.04}, {1.12, -0.04, 0.9, 0.03}};
            for (int e = 0; e < 2; e++) {
                const std::string side = e == 0 ? "Left" : "Right";
                const double d = 2.0, ex = e == 0 ? -0.0315 : 0.0315;
                const double tx = d * std::tan(dot.yaw_deg * M_PI / 180), ty = d * std::tan(dot.pitch_deg * M_PI / 180);
                const double gx = std::atan2(tx - ex, d) * 180 / M_PI / 45, gy = std::atan2(ty, d) * 180 / M_PI / 45;
                values[side + "EyeX"] = float((gx - err[e][1]) / err[e][0]) + values[side + "EyeX"] * 0.01f;
                values[side + "EyeY"] = float((gy - err[e][3]) / err[e][2]) + values[side + "EyeY"] * 0.01f;
                const bool rec = dot.recording;
                if (rec && dot.phase == "closed")
                    values[side + "EyeLid"] = 0.1f;
                values[side + "EyeWiden"] = rec && dot.phase == "wide" ? 0.6f : 0.02f;
                values[side + "EyeSquint"] = rec && dot.phase == "squint" ? 0.65f : 0.08f;
            }
        }
        if (const auto f = eyecal.take_finished(); f && f->helps)
            set_eye(eyecal.load(f->id));
        batch.clear();
        for (const auto &[name, id] : ids)
            batch.push_back({id, Signal{values[name], 1.f, t}});
        raw.update(batch);
        sim_rate.tick();
        if (tick++ % 3 == 0) {   // Camera frames at 30 Hz.
            const uint32_t seed = uint32_t(tick);
            draw_eye(eye_img, 256, 256, values["LeftEyeX"], values["LeftEyeY"], values["LeftEyeLid"],
                     values["LeftEyeDilation"], seed);
            preview.offer_gray("eye_l", eye_img.data(), 256, 256, 256);
            draw_eye(eye_img, 256, 256, values["RightEyeX"], values["RightEyeY"], values["RightEyeLid"],
                     values["RightEyeDilation"], seed + 1);
            preview.offer_gray("eye_r", eye_img.data(), 256, 256, 256);
            draw_face(face_img, 320, 240, values["jawOpen"], values["mouthSmileLeft"], values["mouthSmileRight"],
                      values["mouthPucker"], seed + 2);
            preview.offer_gray("face", face_img.data(), 320, 240, 320);
            auto fr = std::make_shared<Frame>();
            fr->width = 320;
            fr->height = 240;
            fr->stride = 320;
            fr->data = face_img.data();
            fr->size = face_img.size();
            StereoFrame sf;
            sf.left = fr;
            trainer.offer_frames("face", sf);
            frame_rate.tick();
        }
        if (tick % 9 == 0)
            trainer.tick(mono_ns());
    }
    LOG.info("stopping after %.1f s", double(mono_ns() - t0) / 1e9);
    ui.stop();
    router.stop();
    stage.stop();
    return 0;
}
