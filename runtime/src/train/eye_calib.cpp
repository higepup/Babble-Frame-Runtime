#include "train/eye_calib.h"

#include "core/clock.h"
#include "core/log.h"
#include "platform/process.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <ctime>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

namespace {
const babble::log::Logger LOG("eyecal");
}

namespace babble::train {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr double kDeg = M_PI / 180;

// The gaze dots (yaw, pitch in degrees): the fit uses the first list, the check the second.
const std::array<std::array<float, 2>, 9> kGazeDots = {{{0, 0},
                                                       {-20, 0},
                                                       {20, 0},
                                                       {0, 15},
                                                       {0, -15},
                                                       {-20, 15},
                                                       {20, 15},
                                                       {20, -15},
                                                       {-20, -15}}};
const std::array<std::array<float, 2>, 5> kCheckDots = {{{-10, 7}, {10, 7}, {10, -7}, {-10, -7}, {0, 0}}};
constexpr size_t kMinSamples = 8;      // For one dot of one eye.
constexpr size_t kMinFitDots = 6;
constexpr float kOpenLid = 0.5f;       // Gaze samples with a lower lid are blinks.

bool write_text(const fs::path &p, const std::string &text) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    const fs::path tmp = p.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f || !(f << text))
            return false;
    }
    fs::rename(tmp, p, ec);
    return !ec;
}

json read_object(const fs::path &p) {
    std::ifstream f(p);
    if (!f)
        return json::object();
    try {
        json j = json::parse(f);
        return j.is_object() ? j : json::object();
    } catch (const json::exception &) {
        return json::object();
    }
}

double median(std::vector<double> v) {
    if (v.empty())
        return NAN;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

double percentile(std::vector<double> v, double pct) {
    if (v.empty())
        return NAN;
    std::sort(v.begin(), v.end());
    const double pos = pct / 100 * double(v.size() - 1);
    const size_t lo = size_t(pos), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
}

std::string now_text(const char *fmt) {
    const time_t t = time(nullptr);
    tm tmv{};
    localtime_r(&t, &tmv);
    char buf[64];
    strftime(buf, sizeof(buf), fmt, &tmv);
    return buf;
}

// Solves the 3x3 system a x = b (Gaussian elimination with partial pivoting).
bool solve3(std::array<double, 9> a, std::array<double, 3> b, std::array<double, 3> &x) {
    for (int c = 0; c < 3; c++) {
        int p = c;
        for (int r = c + 1; r < 3; r++)
            if (std::fabs(a[size_t(r * 3 + c)]) > std::fabs(a[size_t(p * 3 + c)]))
                p = r;
        if (std::fabs(a[size_t(p * 3 + c)]) < 1e-12)
            return false;
        for (int k = 0; k < 3; k++)
            std::swap(a[size_t(c * 3 + k)], a[size_t(p * 3 + k)]);
        std::swap(b[size_t(c)], b[size_t(p)]);
        for (int r = c + 1; r < 3; r++) {
            const double f = a[size_t(r * 3 + c)] / a[size_t(c * 3 + c)];
            for (int k = c; k < 3; k++)
                a[size_t(r * 3 + k)] -= f * a[size_t(c * 3 + k)];
            b[size_t(r)] -= f * b[size_t(c)];
        }
    }
    for (int r = 2; r >= 0; r--) {
        double s = b[size_t(r)];
        for (int k = r + 1; k < 3; k++)
            s -= a[size_t(r * 3 + k)] * x[size_t(k)];
        x[size_t(r)] = s / a[size_t(r * 3 + r)];
    }
    return true;
}

// One reading of the eye signals: per eye X, Y, Lid, Widen, Squint (NaN = missing).
struct Reading {
    std::array<std::array<double, 5>, 2> v;
};
enum Part { kX, kY, kLid, kWiden, kSquint };

// What one step recorded.
struct Take {
    std::array<std::array<std::vector<double>, 5>, 2> v;
    void add(const Reading &r, bool gaze_only_open) {
        for (size_t e = 0; e < 2; e++) {
            const auto &x = r.v[e];
            const bool open = !std::isfinite(x[kLid]) || x[kLid] >= kOpenLid;
            for (size_t k = 0; k < 5; k++) {
                if (!std::isfinite(x[k]))
                    continue;
                if (gaze_only_open && (k == kX || k == kY) && !open)
                    continue;
                v[e][k].push_back(x[k]);
            }
        }
    }
    // The median gaze of one eye, if it has enough samples.
    std::optional<std::array<double, 2>> gaze(size_t e) const {
        if (v[e][kX].size() < kMinSamples || v[e][kY].size() < kMinSamples)
            return std::nullopt;
        return std::array<double, 2>{median(v[e][kX]), median(v[e][kY])};
    }
};

}

json to_json(const EyeCalStatus &s) {
    json profiles = json::array();
    for (const auto &p : s.profiles)
        profiles.push_back({{"id", p.id},
                            {"name", p.name},
                            {"created", p.created},
                            {"error_before", p.error_before},
                            {"error_after", p.error_after},
                            {"gaze", p.gaze},
                            {"lids", p.lids},
                            {"active", p.active}});
    return {{"available", s.available},
            {"running", s.running},
            {"phase", s.phase},
            {"instruction", s.instruction},
            {"step", s.step},
            {"steps", s.steps},
            {"left_s", s.left_s},
            {"target",
             {{"show", s.target.show},
              {"yaw_deg", s.target.yaw_deg},
              {"pitch_deg", s.target.pitch_deg},
              {"size", s.target.size},
              {"recording", s.target.recording}}},
            {"message", s.message},
            {"failed", s.failed},
            {"last_before", s.last_before},
            {"last_after", s.last_after},
            {"profiles", profiles},
            {"active", s.active}};
}

struct EyeCalibrator::Impl {
    EyeCalDeps deps;
    mutable std::mutex mu;
    EyeCalStatus st;                 // phase .. target, message, last_* (the rest is filled in by status()).
    std::vector<EyeProfileInfo> library;
    std::string active;
    std::optional<Finished> finished;
    std::thread worker;
    std::atomic<bool> cancel{false};
    std::unique_ptr<Process> sound;  // Only the worker uses it.

    fs::path library_dir() const { return deps.data_dir / "training" / "eyes"; }

    // ---- The library ---------------------------------------------------------------------------------------------
    static EyeProfileInfo info_from(const json &j) {
        EyeProfileInfo p;
        p.id = j.value("id", "");
        p.name = j.value("name", p.id);
        p.created = j.value("created", 0.0);
        p.error_before = j.value("error_before", -1.0f);
        p.error_after = j.value("error_after", -1.0f);
        if (auto c = remap::eye_calibration_from_json(j.value("calibration", json::object()))) {
            for (const auto &e : c->eyes) {
                p.gaze = p.gaze || e.gaze;
                p.lids = p.lids || e.lid || e.widen || e.squint;
            }
        }
        return p;
    }
    void refresh_library() {
        library.clear();
        std::error_code ec;
        for (const auto &d : fs::directory_iterator(library_dir(), ec)) {
            if (!d.is_directory())
                continue;
            json j = read_object(d.path() / "calibration.json");
            if (j.empty())
                continue;
            j["id"] = d.path().filename().string();
            library.push_back(info_from(j));
        }
        std::sort(library.begin(), library.end(), [](const auto &a, const auto &b) {
            return a.created != b.created ? a.created > b.created : a.id > b.id;
        });
    }
    std::string new_id() const {
        const std::string base = "e-" + now_text("%Y%m%d-%H%M%S");
        std::string id = base;
        for (int k = 2; fs::exists(library_dir() / id); k++)
            id = base + "-" + std::to_string(k);
        return id;
    }
    bool valid_id(const std::string &id) const {
        return !id.empty() && id.find('/') == std::string::npos && id.find('\\') == std::string::npos && id[0] != '.' &&
               fs::exists(library_dir() / id / "calibration.json");
    }

    // ---- The run -------------------------------------------------------------------------------------------------
    double to_deg(double v) const { return deps.tangent ? std::atan(v) / kDeg : v * deps.max_deg; }
    double to_units(double deg) const {
        deg = std::clamp(deg, -deps.max_deg, deps.max_deg);
        return deps.tangent ? std::tan(deg * kDeg) : deg / deps.max_deg;
    }
    // The direction of the dot from one eye (0 = left), in degrees.
    std::array<double, 2> dot_from_eye(size_t eye, double yaw, double pitch) const {
        const double ipd = deps.ipd && deps.ipd() > 0 ? deps.ipd() : 0.063, d = deps.distance_m;
        const double tx = d * std::tan(yaw * kDeg), ty = d * std::tan(pitch * kDeg);
        const double ex = eye == 0 ? -ipd / 2 : ipd / 2;
        return {std::atan2(tx - ex, d) / kDeg, std::atan2(ty, d) / kDeg};
    }

    void cue(const char *name) {
        static const bool have = Process::find_in_path("pw-play").has_value();
        if (!have || !deps.speak)
            return;
        const fs::path wav = deps.data_dir / "training" / "sounds" / (std::string(name) + ".wav");
        if (!fs::exists(wav))
            return;
        sound = std::make_unique<Process>();
        if (!sound->spawn({"pw-play", wav.string()}, Process::Options{}))
            sound.reset();
    }

    // Reads the eye signals by name (the indices are found again when signals are added).
    struct Sampler {
        const ExpressionState *raw;
        std::vector<Signal> values;
        std::array<std::array<int, 5>, 2> idx{};
        size_t names = 0;
        std::array<uint64_t, 2> last_t{};
        void index() {
            const auto n = raw->names();
            names = n.size();
            static const char *const kParts[5] = {"X", "Y", "Lid", "Widen", "Squint"};
            for (size_t e = 0; e < 2; e++)
                for (size_t k = 0; k < 5; k++) {
                    const std::string want = std::string(e ? "Right" : "Left") + "Eye" + kParts[k];
                    const auto it = std::find(n.begin(), n.end(), want);
                    idx[e][k] = it == n.end() ? -1 : int(it - n.begin());
                }
        }
        // A new reading, if the gaze changed since the last one.
        std::optional<Reading> read() {
            if (!raw)
                return std::nullopt;
            if (raw->count() != names)
                index();
            raw->values(values);
            Reading r;
            bool fresh = false;
            for (size_t e = 0; e < 2; e++) {
                for (size_t k = 0; k < 5; k++) {
                    const int i = idx[e][k];
                    r.v[e][k] = i >= 0 && size_t(i) < values.size() ? double(values[size_t(i)].value) : NAN;
                }
                const int ix = idx[e][kX];
                if (ix >= 0 && size_t(ix) < values.size() && values[size_t(ix)].t_ns != last_t[e]) {
                    last_t[e] = values[size_t(ix)].t_ns;
                    fresh = true;
                }
            }
            return fresh ? std::optional<Reading>(r) : std::nullopt;
        }
    };

    void set_step(const std::string &phase, const std::string &text, size_t step) {
        std::lock_guard lock(mu);
        st.phase = phase;
        st.instruction = text;
        st.step = step;
    }

    // Shows the target for `secs` and records into *take (if not null). Returns false if the run was cancelled.
    bool hold(Sampler &s, GazeTarget t, double secs, Take *take, bool gaze_only_open, float size_from = 1,
              float size_to = 1) {
        const uint64_t t0 = mono_ns(), end = t0 + uint64_t(secs * 1e9);
        uint64_t last_show = 0;
        for (;;) {
            const uint64_t now = mono_ns();
            if (cancel)
                return false;
            if (auto r = s.read(); r && take)
                take->add(*r, gaze_only_open);
            const float f = secs > 0 ? float(double(now - t0) / (secs * 1e9)) : 1.0f;
            t.size = size_from + (size_to - size_from) * std::clamp(f, 0.0f, 1.0f);
            if (now - last_show >= 33'000'000ull || now >= end) {
                last_show = now;
                {
                    std::lock_guard lock(mu);
                    st.target = t;
                    st.left_s = float(double(end > now ? end - now : 0) * 1e-9);
                }
                if (deps.show)
                    deps.show(t);
            }
            if (now >= end)
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    // A dot: it moves there and shrinks (settle), then records (hold).
    bool dot(Sampler &s, const std::string &phase, const std::string &text, float yaw, float pitch, Take &take) {
        GazeTarget t{true, yaw, pitch, 1, false, text, phase};
        if (!hold(s, t, deps.settle_s, nullptr, true, 1.0f, 0.55f))
            return false;
        t.recording = true;
        cue("now");
        return hold(s, t, deps.hold_s, &take, true, 0.45f, 0.4f);
    }

    // A lid step: the instruction with the dot in the centre, a beep, the recording, a beep to relax.
    bool lid_step(Sampler &s, const std::string &phase, const std::string &text, Take &take) {
        GazeTarget t{true, 0, 0, 0.6f, false, text, phase};
        cue("prep");
        if (!hold(s, t, deps.lid_prep_s, nullptr, false))
            return false;
        cue("now");
        t.recording = true;
        const double skip = std::min(0.6, deps.lid_s / 3);   // The time to close / open / squint.
        if (!hold(s, t, skip, nullptr, false) || !hold(s, t, deps.lid_s - skip, &take, false))
            return false;
        cue("relax");
        return true;
    }

    void run() {
        Sampler s{deps.raw, {}};
        s.index();
        const size_t steps = 1 + kGazeDots.size() + kCheckDots.size() + 3;
        size_t step = 0;
        const auto end = [&](const std::string &message, bool failed = true) {
            {
                std::lock_guard lock(mu);
                st.failed = failed;
                st.running = false;
                st.phase = "idle";
                st.instruction.clear();
                st.target = {};
                st.left_s = 0;
                if (!message.empty())
                    st.message = message;
            }
            if (deps.show)
                deps.show(GazeTarget{});
        };
        {
            std::lock_guard lock(mu);
            st.steps = steps;
        }
        // Wait for the dashboard to close (it would cover the dot).
        if (deps.dashboard_open) {
            set_step("waiting", "Close the dashboard to start", 0);
            const uint64_t until = mono_ns() + uint64_t(deps.wait_s * 1e9);
            while (deps.dashboard_open() && mono_ns() < until) {
                if (cancel)
                    return end("Eye calibration stopped");
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        set_step("ready", "Look at the dot and keep your head still", step++);
        cue("prep");
        if (!hold(s, GazeTarget{true, 0, 0, 1, false, "Look at the dot and keep your head still", "ready"},
                  deps.ready_s, nullptr, true))
            return end("Eye calibration stopped");

        Take gaze_all;   // Every open-eye sample of the dots (the Squint baseline).
        std::vector<std::optional<std::array<double, 2>>> fit_raw[2];
        json points = json::array();
        const auto record_dot = [&](const char *phase, float yaw, float pitch, Take &take) {
            for (size_t e = 0; e < 2; e++)
                for (size_t k = 0; k < 5; k++)
                    gaze_all.v[e][k].insert(gaze_all.v[e][k].end(), take.v[e][k].begin(), take.v[e][k].end());
            json eyes = json::array();
            for (size_t e = 0; e < 2; e++) {
                const auto g = take.gaze(e);
                eyes.push_back(g ? json{{"x", (*g)[0]}, {"y", (*g)[1]}, {"samples", take.v[e][kX].size()}} : json());
            }
            points.push_back({{"kind", phase}, {"yaw_deg", yaw}, {"pitch_deg", pitch}, {"eyes", eyes}});
        };
        for (const auto &d : kGazeDots) {
            Take take;
            set_step("gaze", "Look at the dot", step++);
            if (!dot(s, "gaze", "Look at the dot", d[0], d[1], take))
                return end("Eye calibration stopped");
            for (size_t e = 0; e < 2; e++)
                fit_raw[e].push_back(take.gaze(e));
            record_dot("gaze", d[0], d[1], take);
        }

        // The fit of each eye.
        remap::EyeCalibration cal;
        cal.enabled = true;
        std::string notes;
        for (size_t e = 0; e < 2; e++) {
            std::vector<std::array<double, 2>> raw, want;
            for (size_t i = 0; i < kGazeDots.size(); i++) {
                if (!fit_raw[e][i])
                    continue;
                raw.push_back(*fit_raw[e][i]);
                const auto w = dot_from_eye(e, kGazeDots[i][0], kGazeDots[i][1]);
                want.push_back({to_units(w[0]), to_units(w[1])});
            }
            auto &ce = cal.eyes[e];
            if (raw.size() >= kMinFitDots && fit_gaze(raw, want, ce.gx, ce.gy))
                ce.gaze = true;
            else
                notes += std::string(notes.empty() ? "" : "; ") + (e ? "right" : "left") +
                         (raw.size() < kMinFitDots ? " gaze: too few dots seen" : " gaze: the fit looks wrong");
        }

        // The check.
        double before = 0, after = 0;
        size_t n_check = 0;
        for (const auto &d : kCheckDots) {
            Take take;
            set_step("check", "Look at the dot", step++);
            if (!dot(s, "check", "Look at the dot", d[0], d[1], take))
                return end("Eye calibration stopped");
            record_dot("check", d[0], d[1], take);
            for (size_t e = 0; e < 2; e++) {
                const auto g = take.gaze(e);
                if (!g)
                    continue;
                const auto w = dot_from_eye(e, d[0], d[1]);
                const double bx = to_deg((*g)[0]) - w[0], by = to_deg((*g)[1]) - w[1];
                float cx = float((*g)[0]), cy = float((*g)[1]);
                remap::apply_eye_calibration(cal.eyes[e], &cx, &cy, nullptr, nullptr, nullptr);
                const double ax = to_deg(cx) - w[0], ay = to_deg(cy) - w[1];
                before += std::hypot(bx, by);
                after += std::hypot(ax, ay);
                n_check++;
            }
        }
        const bool any_gaze = cal.eyes[0].gaze || cal.eyes[1].gaze;
        const float err_before = n_check ? float(before / double(n_check)) : -1;
        const float err_after = n_check && any_gaze ? float(after / double(n_check)) : -1;

        // The lids.
        Take closed, wide, squint;
        set_step("closed", "Close your eyes gently at the beep, open them at the next", step++);
        if (!lid_step(s, "closed", "Close your eyes gently at the beep, open them at the next", closed))
            return end("Eye calibration stopped");
        set_step("wide", "Open your eyes wide at the beep", step++);
        if (!lid_step(s, "wide", "Open your eyes wide at the beep", wide))
            return end("Eye calibration stopped");
        set_step("squint", "Squint at the beep", step++);
        if (!lid_step(s, "squint", "Squint at the beep", squint))
            return end("Eye calibration stopped");
        bool any_lid = false;
        for (size_t e = 0; e < 2; e++) {
            auto &ce = cal.eyes[e];
            const auto &lc = closed.v[e][kLid];
            if (lc.size() >= kMinSamples) {
                const double c = percentile(lc, 20);
                if (c >= 0 && c < 0.6) {
                    ce.lid = true;
                    ce.closed = float(c);
                }
            }
            const auto &wv = wide.v[e][kWiden];
            if (wv.size() >= kMinSamples) {
                const double w = percentile(wv, 80);
                if (w >= 0.05) {
                    ce.widen = true;
                    ce.wide = float(w);
                }
            }
            const auto &sv = squint.v[e][kSquint];
            const auto &base = gaze_all.v[e][kSquint];
            if (sv.size() >= kMinSamples) {
                const double lo = base.size() >= kMinSamples ? median(base) : 0.0, hi = percentile(sv, 80);
                if (hi - lo >= 0.05) {
                    ce.squint = true;
                    ce.squint_min = float(lo);
                    ce.squint_max = float(hi);
                }
            }
            any_lid = any_lid || ce.lid || ce.widen || ce.squint;
        }
        cue("done");
        if (!any_gaze && !any_lid)
            return end("Eye calibration: nothing could be measured (are the eyes tracked?)");

        // Save it.
        std::string id, message;
        bool helps = true, saved = false;
        {
            std::lock_guard lock(mu);
            id = new_id();
            cal.id = id;
            const json j = {{"id", id},
                            {"name", "Eyes " + now_text("%Y-%m-%d %H:%M")},
                            {"created", double(time(nullptr))},
                            {"error_before", err_before},
                            {"error_after", err_after},
                            {"calibration", remap::to_json(cal)},
                            {"points", points}};
            if (!write_text(library_dir() / id / "calibration.json", j.dump(2)))
                message = "Eye calibration: cannot save it to " + library_dir().string();
            refresh_library();
            if (message.empty()) {
                saved = true;
                char buf[160];
                if (err_before >= 0 && err_after >= 0) {
                    helps = err_after <= err_before + 0.05f;
                    snprintf(buf, sizeof(buf), "Eye calibration: gaze error %.1f° -> %.1f°%s", double(err_before),
                             double(err_after), helps ? "" : " (not better: saved, not used)");
                } else if (err_before >= 0) {
                    snprintf(buf, sizeof(buf), "Eye calibration: gaze error %.1f°, gaze not calibrated",
                             double(err_before));
                } else {
                    snprintf(buf, sizeof(buf), "Eye calibration saved");
                }
                message = buf;
                if (!notes.empty())
                    message += " (" + notes + ")";
                finished = Finished{id, helps};
                st.last_before = err_before;
                st.last_after = err_after;
            }
        }
        LOG.info("%s: %s", id.c_str(), message.c_str());
        end(message, !saved);
    }
};

bool EyeCalibrator::fit_gaze(const std::vector<std::array<double, 2>> &raw,
                             const std::vector<std::array<double, 2>> &want, std::array<float, 3> &gx,
                             std::array<float, 3> &gy) {
    if (raw.size() != want.size() || raw.size() < 3)
        return false;
    // Normal equations of [x y 1] g = target, plus lambda (g - identity) for the ridge.
    constexpr double lambda = 1e-3;
    std::array<double, 9> a{};
    std::array<double, 3> bx{}, by{};
    for (size_t i = 0; i < raw.size(); i++) {
        const double r[3] = {raw[i][0], raw[i][1], 1};
        for (int p = 0; p < 3; p++) {
            for (int q = 0; q < 3; q++)
                a[size_t(p * 3 + q)] += r[p] * r[q];
            bx[size_t(p)] += r[p] * want[i][0];
            by[size_t(p)] += r[p] * want[i][1];
        }
    }
    for (int p = 0; p < 3; p++)
        a[size_t(p * 3 + p)] += lambda;
    bx[0] += lambda;   // The identity of X is (1, 0, 0) and of Y (0, 1, 0).
    by[1] += lambda;
    std::array<double, 3> x{}, y{};
    if (!solve3(a, bx, x) || !solve3(a, by, y))
        return false;
    // Plausible: each axis keeps its direction and a scale of 0.4..2.5, little cross-talk, an offset under 0.5.
    const auto ok = [](double main, double cross, double off) {
        return std::isfinite(main) && std::isfinite(cross) && std::isfinite(off) && main > 0.4 && main < 2.5 &&
               std::fabs(cross) < 0.5 && std::fabs(off) < 0.5;
    };
    if (!ok(x[0], x[1], x[2]) || !ok(y[1], y[0], y[2]))
        return false;
    // The fit must explain the dots: an RMS miss of at most 0.08 units (3.6 deg at 45 deg per unit). An eye that did
    // not follow the dots fails here (the ridge alone would keep it near the identity).
    double se = 0;
    for (size_t i = 0; i < raw.size(); i++) {
        const double ex = x[0] * raw[i][0] + x[1] * raw[i][1] + x[2] - want[i][0];
        const double ey = y[0] * raw[i][0] + y[1] * raw[i][1] + y[2] - want[i][1];
        se += ex * ex + ey * ey;
    }
    if (std::sqrt(se / double(raw.size())) > 0.08)
        return false;
    gx = {float(x[0]), float(x[1]), float(x[2])};
    gy = {float(y[0]), float(y[1]), float(y[2])};
    return true;
}

EyeCalibrator::EyeCalibrator(EyeCalDeps deps) : impl_(std::make_unique<Impl>()) {
    impl_->deps = std::move(deps);
    std::lock_guard lock(impl_->mu);
    impl_->refresh_library();
}

EyeCalibrator::~EyeCalibrator() { stop(); }

bool EyeCalibrator::start(std::string *error) {
    const bool available = status().available;
    std::lock_guard lock(impl_->mu);
    const auto fail = [&](const std::string &m) {   // Called with mu held.
        if (error)
            *error = m;
        impl_->st.message = "Eye calibration: " + m;
        return false;
    };
    if (!available)
        return fail("no gaze signals (is eye tracking on?)");
    if (impl_->st.running)
        return fail("it runs already");
    if (impl_->worker.joinable())
        impl_->worker.join();
    impl_->cancel = false;
    impl_->st.running = true;
    impl_->st.message.clear();
    impl_->st.failed = false;
    impl_->st.step = 0;
    impl_->worker = std::thread([this] { impl_->run(); });
    return true;
}

void EyeCalibrator::stop() {
    impl_->cancel = true;
    if (impl_->worker.joinable())
        impl_->worker.join();
}

EyeCalStatus EyeCalibrator::status() const {
    bool available = false;
    if (impl_->deps.raw)
        for (const auto &n : impl_->deps.raw->names())
            if (n == "LeftEyeX" || n == "RightEyeX")
                available = true;
    std::lock_guard lock(impl_->mu);
    EyeCalStatus s = impl_->st;
    s.available = available;
    s.profiles = impl_->library;
    for (auto &p : s.profiles)
        p.active = p.id == impl_->active;
    s.active = impl_->active;
    return s;
}

std::optional<EyeCalibrator::Finished> EyeCalibrator::take_finished() {
    std::lock_guard lock(impl_->mu);
    auto f = std::move(impl_->finished);
    impl_->finished.reset();
    return f;
}

std::vector<EyeProfileInfo> EyeCalibrator::profiles() const { return status().profiles; }

std::optional<remap::EyeCalibration> EyeCalibrator::load(const std::string &id, std::string *error) const {
    std::lock_guard lock(impl_->mu);
    if (!impl_->valid_id(id)) {
        if (error)
            *error = "no eye calibration " + id;
        return std::nullopt;
    }
    const json j = read_object(impl_->library_dir() / id / "calibration.json");
    auto c = remap::eye_calibration_from_json(j.value("calibration", json::object()), error);
    if (!c)
        return std::nullopt;
    c->enabled = true;
    c->id = id;
    return c;
}

bool EyeCalibrator::rename(const std::string &id, const std::string &name, std::string *error) {
    std::string n = name;
    n.erase(0, n.find_first_not_of(" \t"));
    n.erase(n.find_last_not_of(" \t") + 1);
    std::lock_guard lock(impl_->mu);
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        return false;
    };
    if (!impl_->valid_id(id))
        return fail("no eye calibration " + id);
    if (n.empty() || n.size() > 64 ||
        std::any_of(n.begin(), n.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20; }))
        return fail("a name has 1 to 64 characters");
    const fs::path p = impl_->library_dir() / id / "calibration.json";
    json j = read_object(p);
    j["name"] = n;
    if (!write_text(p, j.dump(2)))
        return fail("cannot save " + p.string());
    impl_->refresh_library();
    return true;
}

bool EyeCalibrator::remove(const std::string &id, std::string *error) {
    std::lock_guard lock(impl_->mu);
    if (!impl_->valid_id(id)) {
        if (error)
            *error = "no eye calibration " + id;
        return false;
    }
    std::error_code ec;
    fs::remove_all(impl_->library_dir() / id, ec);
    impl_->refresh_library();
    if (ec && error)
        *error = ec.message();
    return !ec;
}

void EyeCalibrator::set_active(const std::string &id) {
    std::lock_guard lock(impl_->mu);
    impl_->active = id;
}

}
