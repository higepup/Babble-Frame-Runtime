#include "ui/gaze_target.h"

#include "core/log.h"
#include "platform/steamvr_client.h"

#include <openvr.h>

#include <cmath>

namespace {
const babble::log::Logger LOG("ui.gaze");
}

namespace babble::ui {

namespace {

constexpr double kDeg = M_PI / 180;
constexpr float kDotM = 0.07f;     // The dot's full width at 2 m (2 degrees).
constexpr float kTextW = 1.3f;     // The text panel's width in m.
constexpr uint32_t kSortOrder = 250;

vr::HmdMatrix34_t at(double x, double y, double z) {
    vr::HmdMatrix34_t m{};
    m.m[0][0] = m.m[1][1] = m.m[2][2] = 1;
    m.m[0][3] = float(x);
    m.m[1][3] = float(y);
    m.m[2][3] = float(z);
    return m;
}

}

GazeTargetOverlay::GazeTargetOverlay(SteamVrClient &vr, const std::filesystem::path &fonts_dir, double distance_m)
    : vr_(vr), distance_m_(distance_m) {
    if (!font_.load(fonts_dir / "NotoSans-Medium.ttf"))
        LOG.warn("gaze target: no font in %s; the dot shows without text", fonts_dir.string().c_str());
}

GazeTargetOverlay::~GazeTargetOverlay() {
    std::lock_guard lock(mu_);
    if (connection_ && connection_ == vr_.connection())
        vr_.with_vr([&] {
            vr::VROverlay()->DestroyOverlay(dot_);
            vr::VROverlay()->DestroyOverlay(text_);
        });
}

void GazeTargetOverlay::draw_dot(bool recording) {
    Canvas &c = dot_canvas_;
    c.clear({0, 0, 0, 0});
    c.fill_circle(64, 64, 60, Color::hex(0x101418, 230));
    c.fill_circle(64, 64, 50, Color::hex(0xffffff));
    c.fill_circle(64, 64, 14, recording ? Color::hex(0x2fbf71) : Color::hex(0x101418));
}

void GazeTargetOverlay::draw_text(const std::string &text) {
    Canvas &c = text_canvas_;
    c.clear({0, 0, 0, 0});
    if (text.empty() || !font_.loaded())
        return;
    const float px = 46, w = std::min(float(c.width()) - 40, font_.measure(text, px) + 60);
    const float x = (float(c.width()) - w) / 2;
    c.fill_rect({x, 10, w, 100}, Color::hex(0x101418, 220), 18);
    font_.draw(c, (float(c.width()) - font_.measure(text, px)) / 2, 60 + font_.cap_height(px) / 2, text, px,
               Color::hex(0xffffff));
}

bool GazeTargetOverlay::ensure() {
    if (!vr_.connected())
        return false;
    if (connection_ == vr_.connection() && dot_ && text_)
        return true;
    bool ok = false;
    vr_.with_vr([&] {
        auto *ov = vr::VROverlay();
        for (auto [key, handle] : {std::pair<const char *, uint64_t *>{"babble.gaze_dot", &dot_}, {"babble.gaze_text", &text_}}) {
            vr::VROverlayHandle_t h = 0;
            if (ov->FindOverlay(key, &h) == vr::VROverlayError_None)
                ov->DestroyOverlay(h);
            if (ov->CreateOverlay(key, key, &h) != vr::VROverlayError_None)
                return;
            ov->SetOverlaySortOrder(h, kSortOrder);
            *handle = h;
        }
        ov->SetOverlayWidthInMeters(text_, kTextW);
        ok = true;
    });
    if (!ok) {
        LOG.warn("gaze target: cannot create the overlays");
        return false;
    }
    connection_ = vr_.connection();
    dot_state_ = -1;
    text_valid_ = false;
    shown_ = false;
    return true;
}

void GazeTargetOverlay::show(const train::GazeTarget &t) {
    std::lock_guard lock(mu_);
    if (!t.show) {
        if (shown_ && connection_ == vr_.connection())
            vr_.with_vr([&] {
                vr::VROverlay()->HideOverlay(dot_);
                vr::VROverlay()->HideOverlay(text_);
            });
        shown_ = false;
        return;
    }
    if (!ensure())
        return;
    const int state = t.recording ? 1 : 0;
    if (state != dot_state_)
        draw_dot(t.recording);
    if (!text_valid_ || t.text != text_drawn_)
        draw_text(t.text);
    const double d = distance_m_;
    const double x = d * std::tan(double(t.yaw_deg) * kDeg), y = d * std::tan(double(t.pitch_deg) * kDeg);
    // The text sits under the lowest dots (-15 deg), about 22 degrees down.
    const double text_y = -d * std::tan(22 * kDeg);
    vr_.with_vr([&] {
        auto *ov = vr::VROverlay();
        if (state != dot_state_)
            ov->SetOverlayRaw(dot_, const_cast<uint8_t *>(dot_canvas_.data()), uint32_t(dot_canvas_.width()),
                              uint32_t(dot_canvas_.height()), 4);
        if (!text_valid_ || t.text != text_drawn_)
            ov->SetOverlayRaw(text_, const_cast<uint8_t *>(text_canvas_.data()), uint32_t(text_canvas_.width()),
                              uint32_t(text_canvas_.height()), 4);
        ov->SetOverlayWidthInMeters(dot_, float(kDotM * d / 2.0) * std::max(0.2f, t.size));
        const vr::HmdMatrix34_t dm = at(x, y, -d), tm = at(0, text_y, -d);
        ov->SetOverlayTransformTrackedDeviceRelative(dot_, vr::k_unTrackedDeviceIndex_Hmd, &dm);
        ov->SetOverlayTransformTrackedDeviceRelative(text_, vr::k_unTrackedDeviceIndex_Hmd, &tm);
        if (!shown_) {
            ov->ShowOverlay(dot_);
            ov->ShowOverlay(text_);
        }
    });
    dot_state_ = state;
    text_drawn_ = t.text;
    text_valid_ = true;
    shown_ = true;
}

}
