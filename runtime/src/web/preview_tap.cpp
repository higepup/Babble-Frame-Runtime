#include "web/web_ui.h"

#include "core/clock.h"

#include <algorithm>
#include <cstring>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#pragma GCC diagnostic pop

namespace babble::web {

namespace {

// A view keeps copying frames for this long after the last viewer asked for it.
constexpr uint64_t kWatchNs = 3'000'000'000ull;

const char *view_of(FrameOrigin o) {
    switch (o) {
    case FrameOrigin::MouthL: return "face_l";
    case FrameOrigin::MouthR: return "face_r";
    case FrameOrigin::Face: return "face";
    case FrameOrigin::EyeL: return "eye_l";
    case FrameOrigin::EyeR: return "eye_r";
    }
    return "other";
}

}

struct PreviewTap::View {
    std::mutex mutex;
    std::vector<uint8_t> pixels;     // The newest frame, already cropped and scaled, width * height bytes.
    uint32_t width = 0, height = 0;
    uint64_t seq = 0;                // 0 = no frame yet.
    uint64_t copied_ns = 0;
    std::atomic<uint64_t> watched_ns{0};
    std::vector<uint8_t> jpeg;
    uint64_t jpeg_seq = 0;
};

PreviewTap::PreviewTap(const nlohmann::json &cfg)
    : fps_(std::clamp(cfg.value("fps", 15), 1, 60)), quality_(std::clamp(cfg.value("quality", 75), 10, 100)),
      max_size_(std::clamp(cfg.value("max_size", 400), 32, 2048)) {}

PreviewTap::View &PreviewTap::view(const std::string &name) {
    std::lock_guard lock(mutex_);
    auto &v = views_[name];
    if (!v)
        v = std::make_shared<View>();
    return *v;
}

void PreviewTap::offer_frames(const std::string &, const StereoFrame &frames) {
    for (const FramePtr *f : {&frames.left, &frames.right}) {
        if (!*f || !(*f)->data)
            continue;
        const Frame &fr = **f;
        uint32_t x0 = 0, y0 = 0, w = fr.width, h = fr.height;
        // Crop the 512x512 DSP eye views to the 400x400 eye area, as the camera stream sink does.
        if ((fr.origin == FrameOrigin::EyeL || fr.origin == FrameOrigin::EyeR) && w == 512 && h == 512) {
            y0 = 16;
            x0 = fr.origin == FrameOrigin::EyeL ? 56 : 0;
            w = h = 400;
        }
        const uint32_t stride = fr.stride ? fr.stride : fr.width;
        offer_gray(view_of(fr.origin), fr.data + size_t(y0) * stride + x0, w, h, stride);
    }
}

void PreviewTap::offer_gray(const std::string &name, const uint8_t *data, uint32_t w, uint32_t h, uint32_t stride) {
    if (!data || !w || !h)
        return;
    View &v = view(name);
    const uint64_t now = mono_ns();
    // Copy only while someone watches (and once so the view shows up), and at most fps times per second, so that
    // the pipeline threads do almost nothing when nobody looks. The frame buffers are never held.
    {
        std::lock_guard lock(v.mutex);
        if (v.seq != 0 && now - v.watched_ns.load() > kWatchNs)
            return;
        if (v.seq != 0 && now - v.copied_ns < uint64_t(1e9 / fps_) * 9 / 10)
            return;
    }
    // Scale down by an integer factor (box filter) to fit max_size.
    const uint32_t f = std::max<uint32_t>(1, (std::max(w, h) + uint32_t(max_size_) - 1) / uint32_t(max_size_));
    const uint32_t ow = w / f, oh = h / f;
    if (!ow || !oh)
        return;
    std::vector<uint8_t> px(size_t(ow) * oh);
    if (f == 1) {
        for (uint32_t y = 0; y < oh; y++)
            memcpy(px.data() + size_t(y) * ow, data + size_t(y) * stride, ow);
    } else {
        for (uint32_t y = 0; y < oh; y++)
            for (uint32_t x = 0; x < ow; x++) {
                uint32_t sum = 0;
                for (uint32_t dy = 0; dy < f; dy++) {
                    const uint8_t *row = data + size_t(y * f + dy) * stride + size_t(x) * f;
                    for (uint32_t dx = 0; dx < f; dx++)
                        sum += row[dx];
                }
                px[size_t(y) * ow + x] = uint8_t(sum / (f * f));
            }
    }
    std::lock_guard lock(v.mutex);
    v.pixels.swap(px);
    v.width = ow;
    v.height = oh;
    v.seq++;
    v.copied_ns = now;
}

std::vector<std::string> PreviewTap::views() const {
    std::lock_guard lock(mutex_);
    std::vector<std::string> out;
    for (const auto &[name, v] : views_) {
        std::lock_guard vl(v->mutex);
        if (v->seq)
            out.push_back(name);
    }
    return out;
}

bool PreviewTap::jpeg(const std::string &name, std::vector<uint8_t> *out, uint64_t *seq) {
    std::shared_ptr<View> v;
    {
        std::lock_guard lock(mutex_);
        const auto it = views_.find(name);
        if (it == views_.end())
            return false;
        v = it->second;
    }
    v->watched_ns = mono_ns();
    std::lock_guard lock(v->mutex);
    if (!v->seq)
        return false;
    if (v->jpeg_seq != v->seq) {
        // Encode under the view lock, so several viewers share one encode per frame.
        v->jpeg.clear();
        auto write = [](void *ctx, void *data, int size) {
            auto *buf = static_cast<std::vector<uint8_t> *>(ctx);
            buf->insert(buf->end(), static_cast<uint8_t *>(data), static_cast<uint8_t *>(data) + size);
        };
        if (!stbi_write_jpg_to_func(write, &v->jpeg, int(v->width), int(v->height), 1, v->pixels.data(), quality_) ||
            v->jpeg.empty())
            return false;
        v->jpeg_seq = v->seq;
    }
    *out = v->jpeg;
    if (seq)
        *seq = v->seq;
    return true;
}

}
