// The eye calibration with gaze dots: the fit, a whole run against simulated eyes, the library, and how the remap stage
// applies the result.

#include <doctest/doctest.h>

#include "core/clock.h"
#include "remap/remap.h"
#include "state/expression_state.h"
#include "train/eye_calib.h"

#include <unistd.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <thread>

using namespace babble;
using json = nlohmann::json;
using doctest::Approx;
namespace fs = std::filesystem;

namespace {

constexpr double kDeg = M_PI / 180, kMaxDeg = 45, kIpd = 0.064, kDist = 2.0;

// The real direction of a dot (yaw, pitch from the head) from one eye, in the gaze units (angle / 45 deg).
std::array<double, 2> truth(size_t eye, double yaw, double pitch) {
    const double tx = kDist * std::tan(yaw * kDeg), ty = kDist * std::tan(pitch * kDeg);
    const double ex = eye == 0 ? -kIpd / 2 : kIpd / 2;
    return {std::atan2(tx - ex, kDist) / kDeg / kMaxDeg, std::atan2(ty, kDist) / kDeg / kMaxDeg};
}

// Eyes that look at the dot, with a tracker that is off: raw = (true - offset) / gain, a different error per eye.
struct FakeEyes {
    ExpressionState raw;
    std::array<std::array<SignalId, 5>, 2> ids{};
    std::mutex mu;
    train::GazeTarget target;
    std::atomic<bool> stop{false};
    std::thread feeder;
    // Each eye: x gain, x offset, y gain, y offset.
    const double err[2][4] = {{1.25, 0.06, 0.85, -0.04}, {1.15, -0.05, 0.9, 0.03}};

    FakeEyes() {
        const char *parts[5] = {"X", "Y", "Lid", "Widen", "Squint"};
        for (size_t e = 0; e < 2; e++)
            for (size_t k = 0; k < 5; k++)
                ids[e][k] = raw.add_signal(std::string(e ? "Right" : "Left") + "Eye" + parts[k]);
        feeder = std::thread([this] {
            uint64_t n = 0;
            while (!stop) {
                train::GazeTarget t;
                {
                    std::lock_guard lock(mu);
                    t = target;
                }
                const uint64_t now = mono_ns();
                std::vector<std::pair<SignalId, Signal>> u;
                for (size_t e = 0; e < 2; e++) {
                    const auto g = truth(e, t.yaw_deg, t.pitch_deg);
                    const double noise = 0.004 * std::sin(double(n) * 0.7 + double(e));
                    const double x = (g[0] - err[e][1]) / err[e][0] + noise, y = (g[1] - err[e][3]) / err[e][2] - noise;
                    const bool rec = t.recording;
                    const float lid = rec && t.phase == "closed" ? 0.12f : 1.0f;
                    const float widen = rec && t.phase == "wide" ? 0.62f : 0.0f;
                    const float squint = rec && t.phase == "squint" ? 0.7f : 0.1f;
                    // An eye blinks now and then while it looks at the dots: those samples must not count.
                    const bool blink = (n / 40) % 9 == 0 && t.phase != "closed";
                    const float vals[5] = {float(blink ? 0.0 : x), float(blink ? -0.6 : y), blink ? 0.05f : lid, widen,
                                           squint};
                    for (size_t k = 0; k < 5; k++)
                        u.push_back({ids[e][k], Signal{vals[k], 1, now}});
                }
                raw.update(u);
                n++;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }
    ~FakeEyes() {
        stop = true;
        feeder.join();
    }
};

fs::path temp_data(const char *tag) {
    const fs::path data = fs::temp_directory_path() / (std::string("babble-eyecal-") + tag + "-" + std::to_string(getpid()));
    fs::remove_all(data);
    return data;
}

train::EyeCalDeps fast_deps(FakeEyes &eyes, const fs::path &data) {
    train::EyeCalDeps d;
    d.raw = &eyes.raw;
    d.data_dir = data;
    d.max_deg = kMaxDeg;
    d.ipd = [] { return kIpd; };
    d.distance_m = kDist;
    d.speak = false;
    d.show = [&eyes](const train::GazeTarget &t) {
        std::lock_guard lock(eyes.mu);
        eyes.target = t;
    };
    d.ready_s = 0.05;
    d.settle_s = 0.08;
    d.hold_s = 0.15;
    d.lid_prep_s = 0.05;
    d.lid_s = 0.3;
    d.wait_s = 0;
    return d;
}

bool wait_idle(const train::EyeCalibrator &c, double secs) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(secs);
    while (std::chrono::steady_clock::now() < until) {
        if (!c.status().running)
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
}

}

TEST_CASE("eye calibration: the affine fit recovers a known distortion and rejects nonsense") {
    std::vector<std::array<double, 2>> raw, want;
    for (double x : {-0.4, 0.0, 0.4})
        for (double y : {-0.3, 0.0, 0.3}) {
            want.push_back({x, y});
            raw.push_back({(x - 0.05) / 1.2, (y + 0.02) / 0.9});
        }
    std::array<float, 3> gx, gy;
    REQUIRE(train::EyeCalibrator::fit_gaze(raw, want, gx, gy));
    CHECK(gx[0] == Approx(1.2).epsilon(0.01));
    CHECK(gx[1] == Approx(0).epsilon(0.01));
    CHECK(gx[2] == Approx(0.05).epsilon(0.01));
    CHECK(gy[1] == Approx(0.9).epsilon(0.01));
    CHECK(gy[2] == Approx(-0.02).epsilon(0.01));
    // The eye did not move: no plausible fit.
    std::vector<std::array<double, 2>> still(raw.size(), {0.01, 0.0});
    CHECK_FALSE(train::EyeCalibrator::fit_gaze(still, want, gx, gy));
}

TEST_CASE("eye calibration: the remap stage applies gaze and lid calibration before mapping") {
    remap::EyeCalibration c;
    c.enabled = true;
    c.eyes[0].gaze = true;
    c.eyes[0].gx = {1.2f, 0, 0.05f};
    c.eyes[0].gy = {0, 0.9f, -0.02f};
    c.eyes[0].lid = true;
    c.eyes[0].closed = 0.2f;
    c.eyes[0].widen = true;
    c.eyes[0].wide = 0.5f;
    c.eyes[0].squint = true;
    c.eyes[0].squint_min = 0.1f;
    c.eyes[0].squint_max = 0.6f;
    float x = 0.5f, y = 0.2f, lid = 0.6f, widen = 0.25f, squint = 0.35f;
    remap::apply_eye_calibration(c.eyes[0], &x, &y, &lid, &widen, &squint);
    CHECK(x == Approx(0.65));
    CHECK(y == Approx(0.16));
    CHECK(lid == Approx(0.5));
    CHECK(widen == Approx(0.5));
    CHECK(squint == Approx(0.5));

    // JSON round trip, in a profile.
    remap::Profile p;
    p.eye_calibration = c;
    std::string err;
    const auto back = remap::profile_from_json(remap::to_json(p), &err);
    REQUIRE_MESSAGE(back, err);
    CHECK(back->eye_calibration == c);
    json bad = remap::to_json(c);
    bad["eyes"][0]["closed"] = 0.99;
    CHECK_FALSE(remap::eye_calibration_from_json(bad));

    // The engine: the left eye is calibrated, the right eye (no calibration) passes.
    remap::Engine eng;
    eng.set_profile(p);
    ExpressionState::Snapshot snap;
    snap.names = {"LeftEyeX", "LeftEyeY", "LeftEyeLid", "RightEyeX", "jawOpen"};
    snap.signals = {{0.5f, 1, 1}, {0.2f, 1, 1}, {0.6f, 1, 1}, {0.5f, 1, 1}, {0.3f, 1, 1}};
    std::vector<remap::Engine::Output> out;
    eng.process(snap, 1, out);
    const auto value = [&](const char *n) {
        for (const auto &o : out)
            if (o.name == n)
                return o.mapped.value;
        return -9.0f;
    };
    CHECK(value("LeftEyeX") == Approx(0.65));
    CHECK(value("LeftEyeY") == Approx(0.16));
    CHECK(value("LeftEyeLid") == Approx(0.5));
    CHECK(value("RightEyeX") == Approx(0.5));
    CHECK(value("jawOpen") == Approx(0.3));
    p.eye_calibration.enabled = false;
    eng.set_profile(p);
    eng.process(snap, 2, out);
    CHECK(value("LeftEyeX") == Approx(0.5));
}

TEST_CASE("eye calibration: a run with the dots fits each eye, checks it, measures the lids and saves a profile") {
    const fs::path data = temp_data("run");
    FakeEyes eyes;
    train::EyeCalibrator cal(fast_deps(eyes, data));
    REQUIRE(cal.status().available);
    std::string err;
    REQUIRE_MESSAGE(cal.start(&err), err);
    CHECK_FALSE(cal.start(&err));   // One at a time.
    REQUIRE(wait_idle(cal, 20));
    const auto st = cal.status();
    INFO(st.message);
    const auto fin = cal.take_finished();
    REQUIRE(fin);
    CHECK(fin->helps);
    CHECK_FALSE(cal.take_finished());
    // The tracker was several degrees off; the fit brings it close.
    CHECK(st.last_before > 2.0f);
    CHECK(st.last_after >= 0);
    CHECK(st.last_after < 0.6f);
    REQUIRE(st.profiles.size() == 1);
    CHECK(st.profiles[0].id == fin->id);
    CHECK(st.profiles[0].gaze);
    CHECK(st.profiles[0].lids);

    const auto c = cal.load(fin->id, &err);
    REQUIRE_MESSAGE(c, err);
    CHECK(c->enabled);
    CHECK(c->id == fin->id);
    for (size_t e = 0; e < 2; e++) {
        const auto &ce = c->eyes[e];
        CHECK(ce.gaze);
        CHECK(ce.gx[0] == Approx(eyes.err[e][0]).epsilon(0.05));
        CHECK(ce.gy[1] == Approx(eyes.err[e][2]).epsilon(0.05));
        CHECK(ce.lid);
        CHECK(ce.closed == Approx(0.12).epsilon(0.02));
        CHECK(ce.widen);
        CHECK(ce.wide == Approx(0.62).epsilon(0.02));
        CHECK(ce.squint);
        CHECK(ce.squint_min == Approx(0.1).epsilon(0.02));
        CHECK(ce.squint_max == Approx(0.7).epsilon(0.02));
    }

    // The library: active, rename (survives a restart), delete.
    cal.set_active(fin->id);
    CHECK(cal.status().profiles[0].active);
    REQUIRE(cal.rename(fin->id, "  evening  ", &err));
    CHECK_FALSE(cal.rename(fin->id, "", &err));
    CHECK_FALSE(cal.rename("e-nope", "x", &err));
    {
        train::EyeCalibrator again(fast_deps(eyes, data));
        REQUIRE(again.profiles().size() == 1);
        CHECK(again.profiles()[0].name == "evening");
    }
    CHECK_FALSE(cal.load("../x", &err));
    REQUIRE(cal.remove(fin->id, &err));
    CHECK(cal.profiles().empty());
    fs::remove_all(data);
}

TEST_CASE("eye calibration: stop cancels a run, and there is nothing to calibrate without gaze signals") {
    const fs::path data = temp_data("stop");
    {
        FakeEyes eyes;
        auto deps = fast_deps(eyes, data);
        deps.hold_s = 2;
        train::EyeCalibrator cal(deps);
        REQUIRE(cal.start());
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(cal.status().running);
        cal.stop();
        CHECK_FALSE(cal.status().running);
        CHECK(cal.status().message.find("stopped") != std::string::npos);
        CHECK_FALSE(cal.take_finished());
        CHECK(cal.profiles().empty());
    }
    ExpressionState empty;
    train::EyeCalDeps d;
    d.raw = &empty;
    d.data_dir = data;
    train::EyeCalibrator none(d);
    std::string err;
    CHECK_FALSE(none.status().available);
    CHECK_FALSE(none.start(&err));
    CHECK(err.find("gaze") != std::string::npos);
    fs::remove_all(data);
}
