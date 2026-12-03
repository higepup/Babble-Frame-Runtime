#include "train/trainer.h"

#include "core/clock.h"
#include "core/log.h"
#include "model/face_shapes.h"
#include "model/image_ops.h"
#include "platform/process.h"
#include "state/expression_state.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <set>

namespace {
const babble::log::Logger LOG("train");
}

namespace babble::train {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr char kMagic[8] = {'B', 'B', 'L', 'T', 'R', 'N', '0', '1'};
constexpr uint64_t kFramesTimeoutNs = 1'000'000'000ull;

// TrainerDeps::base_model of the built-in face model ("builtin:<file>"); "" (not known) counts as built-in.
bool is_builtin(const std::string &base_model) {
    return base_model.empty() || base_model.rfind("builtin:", 0) == 0;
}

size_t shape_index(const std::string &name) {
    for (size_t i = 0; i < face::kShapes.size(); i++)
        if (name == face::kShapes[i])
            return i;
    return SIZE_MAX;
}

bool valid_id(const std::string &s) {
    return !s.empty() && s.size() <= 48 &&
           std::all_of(s.begin(), s.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; });
}

bool write_text(const fs::path &p, const std::string &text) {
    const fs::path tmp = p.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << text;
        if (!f)
            return false;
    }
    std::error_code ec;
    fs::rename(tmp, p, ec);
    return !ec;
}

json read_json(const fs::path &p) {
    std::ifstream f(p);
    if (!f)
        return nullptr;
    json j = json::parse(f, nullptr, false);
    return j.is_discarded() ? json() : j;
}

// The JSON object in a file, or an empty object if it is missing or not an object (so .value() is safe).
json read_object(const fs::path &p) {
    json j = read_json(p);
    return j.is_object() ? j : json::object();
}

// The fields of one sample after the uint64 time.
constexpr size_t kLabelBytes = kShapeCount * sizeof(float);

}

// ---- Routine -------------------------------------------------------------------------------------------------------

Routine default_routine() {
    Routine r;
    const auto step = [&](const char *id, const char *group, const char *label, const char *instruction,
                          std::map<std::string, float> targets, double hold = 2.0) {
        r.steps.push_back(Step{id, label, instruction, std::move(targets), hold, group});
    };
    step("neutral", "Neutral", "Neutral face", "Relax your face completely and keep it still", {}, 3.0);
    step("jaw_open", "Jaw", "Jaw open", "Open your jaw as wide as you can", {{"jawOpen", 1}});
    step("jaw_left", "Jaw", "Jaw left", "Slide your jaw to the left", {{"jawLeft", 1}});
    step("jaw_right", "Jaw", "Jaw right", "Slide your jaw to the right", {{"jawRight", 1}});
    step("jaw_forward", "Jaw", "Jaw forward", "Push your jaw forward", {{"jawForward", 1}});
    step("mouth_close", "Jaw", "Closed mouth, jaw open", "Open your jaw halfway but keep your lips together",
         {{"jawOpen", 0.5f}, {"mouthClose", 0.5f}});
    step("smile", "Mouth", "Smile", "Smile wide with both corners", {{"mouthSmileLeft", 1}, {"mouthSmileRight", 1}});
    step("smile_left", "Mouth", "Smile left", "Smile with only the left corner of your mouth", {{"mouthSmileLeft", 1}});
    step("smile_right", "Mouth", "Smile right", "Smile with only the right corner of your mouth",
         {{"mouthSmileRight", 1}});
    step("frown", "Mouth", "Frown", "Pull both mouth corners down", {{"mouthFrownLeft", 1}, {"mouthFrownRight", 1}});
    step("frown_left", "Mouth", "Frown left", "Pull only the left mouth corner down", {{"mouthFrownLeft", 1}});
    step("frown_right", "Mouth", "Frown right", "Pull only the right mouth corner down", {{"mouthFrownRight", 1}});
    step("dimple", "Mouth", "Dimple", "Press both mouth corners back into your cheeks",
         {{"mouthDimpleLeft", 1}, {"mouthDimpleRight", 1}});
    step("stretch", "Mouth", "Stretch", "Stretch your mouth corners sideways and down, like a grimace",
         {{"mouthStretchLeft", 1}, {"mouthStretchRight", 1}});
    step("mouth_left", "Mouth", "Mouth left", "Move your closed mouth to the left", {{"mouthLeft", 1}});
    step("mouth_right", "Mouth", "Mouth right", "Move your closed mouth to the right", {{"mouthRight", 1}});
    step("pucker", "Lips", "Pucker", "Pucker your lips like a kiss", {{"mouthPucker", 1}});
    step("funnel", "Lips", "Funnel", "Make an O shape with your lips, as in 'ooh'", {{"mouthFunnel", 1}});
    step("press", "Lips", "Press lips", "Press your lips together hard", {{"mouthPressLeft", 1}, {"mouthPressRight", 1}});
    step("roll_upper", "Lips", "Roll upper lip", "Roll your upper lip in over your teeth", {{"mouthRollUpper", 1}});
    step("roll_lower", "Lips", "Roll lower lip", "Roll your lower lip in over your teeth", {{"mouthRollLower", 1}});
    step("shrug_upper", "Lips", "Raise upper lip", "Push your upper lip up, like a pout", {{"mouthShrugUpper", 1}});
    step("shrug_lower", "Lips", "Raise lower lip", "Push your lower lip up and out, like a pout",
         {{"mouthShrugLower", 1}});
    step("upper_up", "Lips", "Upper lip up", "Raise your upper lip to show your top teeth",
         {{"mouthUpperUpLeft", 1}, {"mouthUpperUpRight", 1}});
    step("lower_down", "Lips", "Lower lip down", "Pull your lower lip down to show your bottom teeth",
         {{"mouthLowerDownLeft", 1}, {"mouthLowerDownRight", 1}});
    step("cheek_puff", "Cheeks", "Puff cheeks", "Puff out both cheeks with air", {{"cheekPuffLeft", 1}, {"cheekPuffRight", 1}});
    step("cheek_suck", "Cheeks", "Suck cheeks", "Suck your cheeks in", {{"cheekSuckLeft", 1}, {"cheekSuckRight", 1}});
    step("sneer", "Nose", "Sneer", "Wrinkle your nose, like a sneer", {{"noseSneerLeft", 1}, {"noseSneerRight", 1}});
    step("tongue_out", "Tongue", "Tongue out", "Stick your tongue straight out", {{"tongueOut", 1}, {"jawOpen", 0.3f}});
    step("tongue_up", "Tongue", "Tongue up", "Stick your tongue out and point it up",
         {{"tongueOut", 1}, {"tongueUp", 1}, {"jawOpen", 0.3f}});
    step("tongue_down", "Tongue", "Tongue down", "Stick your tongue out and point it down",
         {{"tongueOut", 1}, {"tongueDown", 1}, {"jawOpen", 0.3f}});
    step("tongue_left", "Tongue", "Tongue left", "Stick your tongue out and point it to the left",
         {{"tongueOut", 1}, {"tongueLeft", 1}, {"jawOpen", 0.3f}});
    step("tongue_right", "Tongue", "Tongue right", "Stick your tongue out and point it to the right",
         {{"tongueOut", 1}, {"tongueRight", 1}, {"jawOpen", 0.3f}});
    return r;
}

json to_json(const Routine &r) {
    json steps = json::array();
    for (const auto &s : r.steps)
        steps.push_back({{"id", s.id},
                         {"label", s.label},
                         {"instruction", s.instruction},
                         {"targets", s.targets},
                         {"hold_s", s.hold_s},
                         {"group", s.group}});
    return {{"name", r.name}, {"prep_s", r.prep_s}, {"relax_s", r.relax_s}, {"ramp_s", r.ramp_s},
            {"release_s", r.release_s}, {"steps", steps}};
}

std::optional<Routine> routine_from_json(const json &j, std::string *error) {
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        return std::optional<Routine>();
    };
    if (!j.is_object() || !j.contains("steps") || !j["steps"].is_array())
        return fail("routine: expected {\"steps\": [...]}");
    Routine r;
    try {
        r.name = j.value("name", r.name);
        r.prep_s = j.value("prep_s", r.prep_s);
        r.relax_s = j.value("relax_s", r.relax_s);
        r.ramp_s = j.value("ramp_s", r.ramp_s);
        r.release_s = j.value("release_s", r.release_s);
        std::set<std::string> ids;
        for (const auto &s : j["steps"]) {
            Step st;
            st.id = s.at("id").get<std::string>();
            st.label = s.value("label", st.id);
            st.instruction = s.value("instruction", st.label);
            st.hold_s = s.value("hold_s", 2.0);
            st.group = s.value("group", "Other");
            const json targets = s.value("targets", json::object());   // Named: items() would dangle on a temporary.
            for (const auto &[k, v] : targets.items()) {
                if (shape_index(k) == SIZE_MAX)
                    return fail("routine step " + st.id + ": unknown shape " + k);
                st.targets[k] = v.get<float>();
            }
            if (!valid_id(st.id) || !ids.insert(st.id).second)
                return fail("routine: bad or duplicate step id " + st.id);
            r.steps.push_back(std::move(st));
        }
    } catch (const json::exception &e) {
        return fail(std::string("routine: ") + e.what());
    }
    for (double v : {r.prep_s, r.relax_s, r.ramp_s, r.release_s})
        if (!(v >= 0 && v <= 30))
            return fail("routine: phase times must be in 0..30 s");
    return r;
}

std::optional<float> step_label(const Routine &r, const Step &s, double t) {
    if (t < 0)
        return std::nullopt;
    if (t < r.relax_s)
        return 0.0f;
    t -= r.relax_s;
    if (t < r.ramp_s)
        return r.ramp_s > 0 ? float(t / r.ramp_s) : 1.0f;
    t -= r.ramp_s;
    if (t < s.hold_s)
        return 1.0f;
    t -= s.hold_s;
    if (t < r.release_s)
        return r.release_s > 0 ? float(1.0 - t / r.release_s) : 0.0f;
    return std::nullopt;
}

const char *to_string(Status::Phase p) {
    switch (p) {
    case Status::Phase::Prep: return "prep";
    case Status::Phase::Relax: return "relax";
    case Status::Phase::Ramp: return "ramp";
    case Status::Phase::Hold: return "hold";
    case Status::Phase::Release: return "release";
    default: return "idle";
    }
}

json to_json(const Status &s) {
    json steps = json::array();
    for (const auto &st : s.steps)
        steps.push_back({{"id", st.id}, {"label", st.label}, {"group", st.group}, {"recorded", st.recorded},
                         {"samples", st.samples}, {"quality", st.quality}, {"recorded_at", st.recorded_at},
                         {"base_model", st.base_model}});
    json sets = json::array();
    for (const auto &si : s.sets)
        sets.push_back({{"name", si.name}, {"default", si.is_default}, {"steps", si.steps}, {"samples", si.samples},
                        {"created", si.created}, {"modified", si.modified}});
    json models = json::array();
    for (const auto &m : s.models) {
        json j = {{"id", m.id},           {"name", m.name},     {"kind", m.kind},     {"set", m.set},
                  {"created", m.created}, {"steps", m.steps},   {"frames", m.frames}, {"active", m.active},
};
        if (m.kind == "correction") {
            j["base_model"] = m.base_model;
            j["error_before"] = m.error_before;
            j["error_after"] = m.error_after;
        } else {
            j["val_loss"] = m.val_loss;
        }
        models.push_back(std::move(j));
    }
    return {{"available", s.available},
            {"set", s.set},
            {"base_model", s.base_model},
            {"phase", to_string(s.phase)},
            {"step_id", s.step_id},
            {"step_label", s.step_label},
            {"instruction", s.instruction},
            {"phase_left_s", s.phase_left_s},
            {"label", s.label},
            {"queue_pos", s.queue_pos},
            {"queue_len", s.queue_len},
            {"frames_ok", s.frames_ok},
            {"steps", steps},
            {"sets", sets},
            {"models", models},
            {"correction_ready", s.correction_ready},
            {"correction_active", s.correction_active},
            {"correction_error", s.correction_error},
            {"active_correction", s.active_correction},
            {"active_personal", s.active_personal},
            {"cnn_available", s.cnn_available},
            {"cnn_unavailable", s.cnn_unavailable},
            {"cnn_running", s.cnn_running},
            {"cnn_progress", s.cnn_progress},
            {"cnn_text", s.cnn_text},
            {"cnn_model", s.cnn_model},
            {"message", s.message}};
}

// ---- Trainer -------------------------------------------------------------------------------------------------------

struct Trainer::Impl {
    TrainerDeps deps;
    Routine *routine = nullptr;
    mutable std::mutex mu;

    fs::path set_dir;
    std::string set;
    std::map<std::string, StepStatus> steps;   // By id, the recorded takes of the open set.
    std::vector<SetInfo> sets_cache;           // Refreshed when sets or takes change.
    std::vector<ModelInfo> models_cache;       // Newest first; refreshed when the library changes.
    std::string base_now;                      // The face model that runs now (TrainerDeps::base_model).

    // The recording.
    std::vector<std::string> queue;
    size_t queue_pos = 0;
    const Step *step = nullptr;
    uint64_t step_start_ns = 0;     // The start of the prep of the current step.
    FILE *file = nullptr;           // The .tmp file of the current take.
    fs::path file_path;
    uint32_t samples = 0;
    uint64_t last_frame_ns = 0;
    std::string take_base;          // The face model while the queue records.
    Status::Phase spoken = Status::Phase::Idle;
    // The base model's output for each shape: the index in the raw state, found once per take.
    std::vector<int> base_index;
    std::vector<Signal> raw_values;
    std::vector<uint8_t> image;
    // Per target shape of the take: sums for the correlation of the base output with the label.
    struct Corr {
        size_t shape;
        double n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    };
    std::vector<Corr> corr;

    // Training.
    bool correction_on = false;
    std::string correction_model;   // The library id of the applied correction.
    std::unique_ptr<Process> cnn;
    std::string cnn_id;             // The library id the running personal model will get.
    std::string cnn_set;
    std::vector<std::string> cnn_steps;
    uint64_t cnn_frames = 0;
    float cnn_val_loss = 0;
    std::string cnn_out_buf;
    float cnn_progress = 0;
    std::string cnn_text;
    std::string message;

    fs::path training_dir() const { return deps.data_dir / "training"; }
    fs::path sets_dir() const { return training_dir() / "sets"; }
    fs::path library_dir() const { return training_dir() / "models"; }

    // Audio cues on the headset (it has no text-to-speech voice): short tones played with pw-play, which returns
    // at once while the sound plays. The text of each step shows on the Train page.
    std::unique_ptr<Process> sound;
    void cue(const char *name) {
        static const bool have = Process::find_in_path("pw-play").has_value();
        if (!have || !deps.speak)
            return;
        const fs::path wav = training_dir() / "sounds" / (std::string(name) + ".wav");
        if (!fs::exists(wav))
            return;
        sound = std::make_unique<Process>();   // Replacing the last one stops a sound that still plays.
        if (!sound->spawn({"pw-play", wav.string()}, Process::Options{}))
            sound.reset();
    }
    // Writes the cue sounds once: 16-bit mono WAV files of sine tones with soft edges.
    void write_sounds() const {
        const fs::path dir = training_dir() / "sounds";
        std::error_code ec;
        fs::create_directories(dir, ec);
        const auto tones = [&](const char *name, std::vector<std::pair<double, double>> parts) {   // (Hz, s), 0 Hz = pause
            const fs::path p = dir / (std::string(name) + ".wav");
            if (fs::exists(p))
                return;
            const int rate = 22050;
            std::vector<int16_t> pcm;
            for (const auto &[hz, secs] : parts) {
                const size_t n = size_t(secs * rate);
                for (size_t i = 0; i < n; i++) {
                    const double edge = std::min({1.0, double(i) / 300.0, double(n - i) / 300.0});
                    pcm.push_back(hz > 0 ? int16_t(9000 * edge * std::sin(2 * M_PI * hz * double(i) / rate)) : 0);
                }
            }
            const uint32_t data = uint32_t(pcm.size() * 2);
            std::ofstream f(p, std::ios::binary);
            const auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); };
            const auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char *>(&v), 2); };
            f.write("RIFF", 4);
            u32(36 + data);
            f.write("WAVEfmt ", 8);
            u32(16);
            u16(1);
            u16(1);
            u32(rate);
            u32(rate * 2);
            u16(2);
            u16(16);
            f.write("data", 4);
            u32(data);
            f.write(reinterpret_cast<const char *>(pcm.data()), data);
        };
        tones("prep", {{523, 0.09}, {0, 0.06}, {523, 0.09}});
        tones("now", {{988, 0.16}});
        tones("relax", {{659, 0.14}});
        tones("done", {{523, 0.1}, {659, 0.1}, {784, 0.18}});
    }

    // ---- Sets ----

    std::vector<std::string> set_names() const {
        std::vector<std::string> out;
        std::error_code ec;
        for (fs::directory_iterator it(sets_dir(), ec), end; !ec && it != end; it.increment(ec))
            if (it->is_directory(ec) && fs::exists(it->path() / "session.json"))
                out.push_back(it->path().filename().string());
        std::sort(out.begin(), out.end(), [](const std::string &x, const std::string &y) {
            if ((x == kDefault) != (y == kDefault))
                return x == kDefault;   // "default" first.
            return x < y;
        });
        return out;
    }
    static constexpr const char *kDefault = Trainer::kDefaultSet;

    bool write_set(const fs::path &dir, const std::string &name, const Routine &r) const {
        std::error_code ec;
        fs::create_directories(dir, ec);
        json shapes = json::array();
        for (const char *s : face::kShapes)
            shapes.push_back(s);
        const json session = {{"name", name},
                              {"created", double(time(nullptr))},
                              {"routine", to_json(r)},
                              {"shapes", shapes},
                              {"image", {{"width", kImageSize}, {"height", kImageSize}}}};
        return !ec && write_text(dir / "session.json", session.dump(2));
    }

    void remember_set() const { write_text(training_dir() / "state.json", json{{"set", set}}.dump(2)); }

    void refresh_sets() {
        sets_cache.clear();
        for (const auto &name : set_names()) {
            SetInfo si{name, name == kDefault};
            const fs::path dir = sets_dir() / name;
            si.created = read_object(dir / "session.json").value("created", 0.0);
            std::error_code ec;
            for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                const std::string f = it->path().filename().string();
                if (f.rfind("step_", 0) != 0 || it->path().extension() != ".json")
                    continue;
                const json j = read_json(it->path());
                if (!j.is_object() || !fs::exists(dir / (f.substr(0, f.size() - 5) + ".bin")))
                    continue;
                si.steps++;
                si.samples += j.value("samples", 0u);
                si.modified = std::max(si.modified, j.value("recorded_at", 0.0));
            }
            sets_cache.push_back(std::move(si));
        }
    }

    void refresh_steps() {
        steps.clear();
        for (const auto &s : routine->steps) {
            StepStatus st{s.id, s.label, s.group};
            const json j = read_json(set_dir / ("step_" + s.id + ".json"));
            if (j.is_object() && fs::exists(set_dir / ("step_" + s.id + ".bin"))) {
                st.recorded = true;
                st.samples = j.value("samples", 0u);
                st.quality = j.value("quality", 0.0f);
                st.recorded_at = j.value("recorded_at", 0.0);
                st.base_model = j.value("base_model", "");
            }
            steps[s.id] = st;
        }
    }

    bool open(const std::string &name, std::string *error) {
        const fs::path dir = sets_dir() / name;
        const json j = read_json(dir / "session.json");
        if (!Trainer::valid_set_name(name) || !j.is_object()) {
            if (error)
                *error = "no recording set " + name;
            return false;
        }
        // The set keeps the routine it was recorded with, so the steps stay consistent.
        *routine = default_routine();
        if (j.contains("routine"))
            if (auto r = routine_from_json(j["routine"]))
                *routine = std::move(*r);
        set_dir = dir;
        set = name;
        refresh_steps();
        refresh_sets();
        remember_set();
        return true;
    }

    // ---- The model library ----

    std::string new_model_id(const char *prefix) const {
        const time_t t = time(nullptr);
        struct tm tm {};
        localtime_r(&t, &tm);
        char buf[64];
        strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &tm);
        std::string id = std::string(prefix) + "-" + buf;
        for (int n = 2; fs::exists(library_dir() / id); n++)
            id = std::string(prefix) + "-" + buf + "-" + std::to_string(n);
        return id;
    }

    static std::string default_model_name(const std::string &set_name, const std::string &kind) {
        const time_t t = time(nullptr);
        struct tm tm {};
        localtime_r(&t, &tm);
        char buf[32];
        strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &tm);
        return set_name + " " + (kind == "correction" ? "correction" : "personal model") + " " + buf;
    }

    static ModelInfo model_from_json(const json &j) {
        ModelInfo m;
        m.id = j.value("id", "");
        m.name = j.value("name", m.id);
        m.kind = j.value("kind", "");
        m.set = j.value("set", "");
        m.created = j.value("created", 0.0);
        m.steps = j.value("steps", std::vector<std::string>{});
        m.frames = j.value("frames", uint64_t(0));
        m.base_model = j.value("base_model", "");
        m.error_before = j.value("error_before", 0.0f);
        m.error_after = j.value("error_after", 0.0f);
        m.val_loss = j.value("val_loss", 0.0f);
        return m;
    }
    static json model_to_json(const ModelInfo &m) {
        json j = {{"id", m.id}, {"name", m.name}, {"kind", m.kind}, {"set", m.set},
                  {"created", m.created}, {"steps", m.steps}, {"frames", m.frames}};
        if (m.kind == "correction") {
            j["base_model"] = m.base_model;
            j["error_before"] = m.error_before;
            j["error_after"] = m.error_after;
        } else {
            j["val_loss"] = m.val_loss;
        }
        return j;
    }
    // The name, with " (2)", " (3)"... if a model of the library has it (two runs in the same minute).
    std::string unique_model_name(const std::string &name) const {
        const auto taken = [&](const std::string &n) {
            return std::any_of(models_cache.begin(), models_cache.end(), [&](const ModelInfo &m) { return m.name == n; });
        };
        std::string out = name;
        for (int n = 2; taken(out); n++)
            out = name + " (" + std::to_string(n) + ")";
        return out;
    }
    bool save_model(const ModelInfo &m) const { return write_text(library_dir() / m.id / "model.json", model_to_json(m).dump(2)); }

    void refresh_library() {
        models_cache.clear();
        std::error_code ec;
        for (fs::directory_iterator it(library_dir(), ec), end; !ec && it != end; it.increment(ec)) {
            const json j = read_json(it->path() / "model.json");
            if (!j.is_object())
                continue;
            ModelInfo m = model_from_json(j);
            m.id = it->path().filename().string();   // The folder is the truth.
            if (m.kind == "correction" ? fs::exists(it->path() / "correction.json")
                                       : m.kind == "personal" && fs::exists(it->path() / "personal.onnx"))
                models_cache.push_back(std::move(m));
        }
        std::sort(models_cache.begin(), models_cache.end(), [](const ModelInfo &x, const ModelInfo &y) {
            return x.created != y.created ? x.created > y.created : x.id > y.id;
        });
    }

    const ModelInfo *find_model(const std::string &id) const {
        for (const auto &m : models_cache)
            if (m.id == id)
                return &m;
        return nullptr;
    }

    std::string active_personal() const {
        const std::string prefix = "custom:personal-";
        if (base_now.rfind(prefix, 0) != 0 || base_now.size() < prefix.size() + 5 ||
            base_now.compare(base_now.size() - 5, 5, ".onnx") != 0)
            return "";
        const std::string id = base_now.substr(prefix.size(), base_now.size() - prefix.size() - 5);
        return find_model(id) ? id : "";
    }

    std::string latest(const std::string &kind) const {
        for (const auto &m : models_cache)   // Newest first.
            if (m.kind == kind && m.set == set)
                return m.id;
        return "";
    }

    // Moves the per-session folders of older runtimes (training/<session>/) to sets/, and their trained correction
    // and model into the library.
    void migrate() {
        std::error_code ec;
        fs::create_directories(sets_dir(), ec);
        fs::create_directories(library_dir(), ec);
        std::string newest;
        double newest_t = -1;
        std::vector<fs::path> old;
        for (fs::directory_iterator it(training_dir(), ec), end; !ec && it != end; it.increment(ec)) {
            const std::string f = it->path().filename().string();
            if (it->is_directory(ec) && f != "sets" && f != "models" && f != "sounds" &&
                fs::exists(it->path() / "session.json"))
                old.push_back(it->path());
        }
        for (const fs::path &dir : old) {
            const std::string name = dir.filename().string();
            if (!Trainer::valid_set_name(name) || fs::exists(sets_dir() / name)) {
                LOG.warn("training: cannot move the older session %s to the recording sets", dir.c_str());
                continue;
            }
            const double created = read_object(dir / "session.json").value("created", 0.0);
            std::vector<std::string> recorded;
            for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                const std::string f = it->path().filename().string();
                if (f.rfind("step_", 0) == 0 && it->path().extension() == ".bin")
                    recorded.push_back(f.substr(5, f.size() - 9));
            }
            std::sort(recorded.begin(), recorded.end());
            if (fs::exists(dir / "correction.json")) {
                ModelInfo m{new_model_id("c"), name + " correction", "correction", name, created, recorded};
                fs::create_directories(library_dir() / m.id, ec);
                fs::rename(dir / "correction.json", library_dir() / m.id / "correction.json", ec);
                if (!ec)
                    save_model(m);
            }
            if (fs::exists(dir / "model" / "personal.onnx")) {
                ModelInfo m{new_model_id("p"), name + " personal model", "personal", name, created, recorded};
                fs::rename(dir / "model", library_dir() / m.id, ec);
                if (!ec) {
                    fs::rename(dir / "train.log", library_dir() / m.id / "train.log", ec);
                    save_model(m);
                }
            }
            fs::rename(dir, sets_dir() / name, ec);
            if (ec) {
                LOG.warn("training: cannot move %s: %s", dir.c_str(), ec.message().c_str());
                continue;
            }
            LOG.info("training: moved the older session %s to the recording sets", name.c_str());
            if (created > newest_t) {
                newest_t = created;
                newest = name;
            }
        }
        // Open the newest moved session, so the user finds their recording where they left it.
        if (!newest.empty() && !fs::exists(training_dir() / "state.json"))
            write_text(training_dir() / "state.json", json{{"set", newest}}.dump(2));
    }

    // ---- Recording ----

    void abort_take() {
        if (file) {
            fclose(file);
            file = nullptr;
            std::error_code ec;
            fs::remove(file_path, ec);
        }
        step = nullptr;
    }

    void begin_take(uint64_t now) {
        step = nullptr;
        while (queue_pos < queue.size()) {
            const auto it = std::find_if(routine->steps.begin(), routine->steps.end(),
                                         [&](const Step &s) { return s.id == queue[queue_pos]; });
            if (it != routine->steps.end()) {
                step = &*it;
                break;
            }
            queue_pos++;
        }
        if (!step)
            return;
        step_start_ns = now;
        samples = 0;
        spoken = Status::Phase::Idle;
        corr.clear();
        for (const auto &[shape, v] : step->targets)
            if (v != 0)
                corr.push_back({shape_index(shape)});
        // The base outputs: the face shapes in the raw state.
        base_index.assign(kShapeCount, -1);
        if (deps.raw) {
            const auto names = deps.raw->names();
            for (size_t i = 0; i < kShapeCount; i++)
                for (size_t k = 0; k < names.size(); k++)
                    if (names[k] == face::kShapes[i])
                        base_index[i] = int(k);
        }
        file_path = set_dir / ("step_" + step->id + ".bin.tmp");
        file = fopen(file_path.c_str(), "wb");
        if (!file) {
            message = "cannot write " + file_path.string();
            LOG.error("%s", message.c_str());
            step = nullptr;
            queue.clear();
            return;
        }
        const uint32_t wh[2] = {uint32_t(kImageSize), uint32_t(kImageSize)};
        fwrite(kMagic, 1, sizeof(kMagic), file);
        fwrite(wh, sizeof(uint32_t), 2, file);
    }

    float take_quality() const {
        if (corr.empty())
            return 1.0f;   // Neutral: nothing to follow.
        double q = 0;
        for (const auto &c : corr) {
            const double vx = c.n * c.sxx - c.sx * c.sx, vy = c.n * c.syy - c.sy * c.sy;
            const double r = vx > 1e-12 && vy > 1e-12 ? (c.n * c.sxy - c.sx * c.sy) / std::sqrt(vx * vy) : 0.0;
            q += std::clamp(r, 0.0, 1.0);
        }
        return float(q / double(corr.size()));
    }

    void finish_take(uint64_t now) {
        if (!file || !step)
            return;
        fclose(file);
        file = nullptr;
        const fs::path final_path = set_dir / ("step_" + step->id + ".bin");
        if (samples < 10) {
            std::error_code ec;
            fs::remove(file_path, ec);
            message = step->label + ": only " + std::to_string(samples) + " frames, take not kept (is the face camera on?)";
            LOG.warn("training: %s", message.c_str());
        } else {
            std::error_code ec;
            fs::rename(file_path, final_path, ec);
            const json meta = {{"id", step->id},
                               {"samples", samples},
                               {"recorded_at", double(time(nullptr))},
                               {"duration_s", routine->step_duration(*step)},
                               {"base", std::any_of(base_index.begin(), base_index.end(), [](int i) { return i >= 0; })},
                               {"base_model", take_base},
                               {"quality", take_quality()}};
            write_text(set_dir / ("step_" + step->id + ".json"), meta.dump(2));
            LOG.info("training: recorded %s in set %s (%u frames, quality %.2f)", step->id.c_str(), set.c_str(), samples,
                     take_quality());
        }
        refresh_steps();
        queue_pos++;
        begin_take(now);
        if (!step) {
            queue.clear();
            queue_pos = 0;
            refresh_sets();
            if (message.empty() || message.find("not kept") == std::string::npos)
                message = "Recording done";
            cue("done");
        }
    }

    Status::Phase phase_at(uint64_t now, float *left, float *label) const {
        if (!step)
            return Status::Phase::Idle;
        const double t = double(now - step_start_ns) * 1e-9;
        const Routine &r = *routine;
        double edges[] = {r.prep_s, r.relax_s, r.ramp_s, step->hold_s, r.release_s};
        const Status::Phase phases[] = {Status::Phase::Prep, Status::Phase::Relax, Status::Phase::Ramp,
                                        Status::Phase::Hold, Status::Phase::Release};
        double acc = 0;
        for (int i = 0; i < 5; i++) {
            if (t < acc + edges[i]) {
                if (left)
                    *left = float(acc + edges[i] - t);
                if (label)
                    *label = i == 0 ? 0.0f : step_label(r, *step, t - r.prep_s).value_or(0.0f);
                return phases[i];
            }
            acc += edges[i];
        }
        if (left)
            *left = 0;
        return Status::Phase::Release;
    }

    // Ends a personal model run: on success it joins the library, else its folder goes.
    void end_cnn(bool ok) {
        const fs::path dir = library_dir() / cnn_id;
        std::error_code ec;
        if (ok && fs::exists(dir / "personal.onnx") && fs::exists(dir / "personal.json")) {
            ModelInfo m{cnn_id, unique_model_name(default_model_name(cnn_set, "personal")), "personal", cnn_set, double(time(nullptr)),
                        cnn_steps, cnn_frames};
            m.val_loss = cnn_val_loss;
            save_model(m);
            refresh_library();
        } else {
            fs::remove_all(dir, ec);
        }
        cnn.reset();
        cnn_id.clear();
    }
};

namespace {
std::string fail_with(std::string *error, const std::string &m) {
    if (error)
        *error = m;
    return m;
}
// "<prefix> 2026-12-03 14.05", shortened to fit a set name, with " 2", " 3"... if that set exists.
std::string dated_set_name(const fs::path &sets_dir, std::string prefix) {
    const time_t t = time(nullptr);
    struct tm tm {};
    localtime_r(&t, &tm);
    char buf[32];
    strftime(buf, sizeof(buf), " %Y-%m-%d %H.%M", &tm);
    const std::string stamp = buf;
    if (prefix.size() + stamp.size() + 3 > 48)
        prefix.resize(48 - stamp.size() - 3);
    while (!prefix.empty() && prefix.back() == ' ')
        prefix.pop_back();
    std::string name = prefix + stamp;
    for (int n = 2; fs::exists(sets_dir / name); n++)
        name = prefix + stamp + " " + std::to_string(n);
    return name;
}
}

bool Trainer::valid_set_name(const std::string &name) {
    return !name.empty() && name.size() <= 48 && name[0] != '.' && name[0] != ' ' && name.back() != ' ' &&
           std::all_of(name.begin(), name.end(), [](char c) {
               return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ' ' ||
                      c == '-' || c == '_' || c == '.';
           });
}

Trainer::Trainer(TrainerDeps deps) : impl_(std::make_unique<Impl>()), routine_(default_routine()) {
    impl_->deps = std::move(deps);
    impl_->routine = &routine_;
    std::lock_guard lock(impl_->mu);
    impl_->migrate();
    impl_->refresh_library();
    impl_->refresh_sets();
    if (impl_->deps.speak)
        impl_->write_sounds();
}

Trainer::~Trainer() { stop(); }

void Trainer::stop() {
    std::lock_guard lock(impl_->mu);
    impl_->abort_take();
    impl_->queue.clear();
    if (impl_->cnn) {
        impl_->cnn->terminate(1000);
        impl_->end_cnn(false);
    }
}

// ---- Sets ----------------------------------------------------------------------------------------------------------

std::vector<std::string> Trainer::sets() const {
    std::lock_guard lock(impl_->mu);
    return impl_->set_names();
}

bool Trainer::open_set(const std::string &name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    std::string pick = name;
    if (pick.empty()) {
        pick = read_object(im.training_dir() / "state.json").value("set", "");
        if (!valid_set_name(pick) || !fs::exists(im.sets_dir() / pick / "session.json"))
            pick = kDefaultSet;
    }
    if (pick == kDefaultSet && !fs::exists(im.sets_dir() / pick / "session.json") &&
        !im.write_set(im.sets_dir() / pick, pick, default_routine())) {
        fail_with(error, "cannot create " + (im.sets_dir() / pick).string());
        return false;
    }
    if (!im.open(pick, error))
        return false;
    im.message = "Opened the recording set \"" + pick + "\"";
    return true;
}

bool Trainer::create_set(const std::string &name_in, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    const std::string name = name_in.empty() ? dated_set_name(im.sets_dir(), "set") : name_in;
    if (!valid_set_name(name)) {
        fail_with(error, "a set name has 1 to 48 letters, digits, spaces, '-', '_' or '.'");
        return false;
    }
    const fs::path dir = im.sets_dir() / name;
    if (fs::exists(dir)) {
        fail_with(error, "a set named " + name + " exists");
        return false;
    }
    if (!im.write_set(dir, name, default_routine())) {
        fail_with(error, "cannot create " + dir.string());
        return false;
    }
    LOG.info("training: new recording set %s", name.c_str());
    if (!im.open(name, error))
        return false;
    im.message = "New recording set \"" + name + "\"";
    return true;
}

bool Trainer::copy_set(const std::string &name_in, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    const std::string new_name = name_in.empty() ? dated_set_name(im.sets_dir(), im.set) : name_in;
    if (!valid_set_name(new_name)) {
        fail_with(error, "a set name has 1 to 48 letters, digits, spaces, '-', '_' or '.'");
        return false;
    }
    const fs::path dir = im.sets_dir() / new_name;
    if (fs::exists(dir)) {
        fail_with(error, "a set named " + new_name + " exists");
        return false;
    }
    std::error_code ec;
    fs::create_directories(dir, ec);
    for (fs::directory_iterator it(im.set_dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path &p = it->path();
        if (!it->is_regular_file() || p.extension() == ".tmp")
            continue;
        std::error_code cec;
        fs::copy_file(p, dir / p.filename(), fs::copy_options::overwrite_existing, cec);
        if (cec) {
            fs::remove_all(dir, ec);
            fail_with(error, "cannot copy " + p.filename().string() + ": " + cec.message());
            return false;
        }
    }
    json session = read_json(dir / "session.json");
    if (session.is_object()) {
        session["name"] = new_name;
        session["copied_from"] = im.set;
        write_text(dir / "session.json", session.dump(2));
    }
    im.refresh_sets();
    im.message = "Saved a copy of \"" + im.set + "\" as \"" + new_name + "\"";
    LOG.info("training: copied set %s to %s", im.set.c_str(), new_name.c_str());
    return true;
}

bool Trainer::rename_set(const std::string &new_name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    if (im.set == kDefaultSet) {
        fail_with(error, "the default set keeps its name; save a copy instead");
        return false;
    }
    if (!valid_set_name(new_name) || new_name == kDefaultSet) {
        fail_with(error, "a set name has 1 to 48 letters, digits, spaces, '-', '_' or '.', and is not default");
        return false;
    }
    if (new_name == im.set)
        return true;
    const fs::path dir = im.sets_dir() / new_name;
    if (fs::exists(dir)) {
        fail_with(error, "a set named " + new_name + " exists");
        return false;
    }
    if (im.cnn && im.cnn_set == im.set) {
        fail_with(error, "a model is training from this set");
        return false;
    }
    std::error_code ec;
    fs::rename(im.set_dir, dir, ec);
    if (ec) {
        fail_with(error, "cannot rename: " + ec.message());
        return false;
    }
    if (json session = read_json(dir / "session.json"); session.is_object()) {
        session["name"] = new_name;
        write_text(dir / "session.json", session.dump(2));
    }
    // The models trained from it keep pointing at it.
    for (auto m : im.models_cache)
        if (m.set == im.set) {
            m.set = new_name;
            im.save_model(m);
        }
    const std::string old = im.set;
    im.refresh_library();
    im.open(new_name, nullptr);
    im.message = "Renamed \"" + old + "\" to \"" + new_name + "\"";
    return true;
}

bool Trainer::delete_set(const std::string &name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (name == kDefaultSet) {
        fail_with(error, "the default set cannot be deleted; forget its takes instead");
        return false;
    }
    if (!valid_set_name(name) || !fs::exists(im.sets_dir() / name / "session.json")) {
        fail_with(error, "no recording set " + name);
        return false;
    }
    if (im.step && name == im.set) {
        fail_with(error, "stop the recording first");
        return false;
    }
    if (im.cnn && im.cnn_set == name) {
        fail_with(error, "a model is training from this set");
        return false;
    }
    std::error_code ec;
    fs::remove_all(im.sets_dir() / name, ec);
    if (ec) {
        fail_with(error, "cannot delete: " + ec.message());
        return false;
    }
    LOG.info("training: deleted recording set %s", name.c_str());
    if (name == im.set) {
        if (!fs::exists(im.sets_dir() / kDefaultSet / "session.json"))
            im.write_set(im.sets_dir() / kDefaultSet, kDefaultSet, default_routine());
        im.open(kDefaultSet, nullptr);
    }
    im.refresh_sets();
    im.message = "Deleted the recording set \"" + name + "\"; its trained models are kept";
    return true;
}

// ---- Recording -----------------------------------------------------------------------------------------------------

bool Trainer::record(const std::vector<std::string> &step_ids, std::string *error) {
    const std::string base = impl_->deps.base_model ? impl_->deps.base_model() : std::string();
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    im.base_now = base;
    if (im.set_dir.empty()) {
        fail_with(error, "no recording set");
        return false;
    }
    if (im.step || (im.cnn && im.cnn->running())) {
        fail_with(error, im.step ? "already recording" : "a model is training");
        return false;
    }
    std::vector<std::string> q;
    for (const auto &id : step_ids)
        if (std::any_of(routine_.steps.begin(), routine_.steps.end(), [&](const Step &s) { return s.id == id; }))
            q.push_back(id);
    if (q.empty()) {
        fail_with(error, "no known steps to record");
        return false;
    }
    im.queue = std::move(q);
    im.queue_pos = 0;
    im.take_base = base;
    im.message.clear();
    im.last_frame_ns = mono_ns();
    im.begin_take(mono_ns());
    LOG.info("training: recording %zu steps into set %s", im.queue.size(), im.set.c_str());
    return im.step != nullptr;
}

bool Trainer::record_all(std::string *error) {
    std::vector<std::string> ids;
    for (const auto &s : routine_.steps)
        ids.push_back(s.id);
    return record(ids, error);
}

bool Trainer::record_missing(std::string *error) {
    std::vector<std::string> ids;
    {
        std::lock_guard lock(impl_->mu);
        for (const auto &s : routine_.steps)
            if (!impl_->steps[s.id].recorded)
                ids.push_back(s.id);
    }
    if (ids.empty()) {
        fail_with(error, "every step is recorded");
        return false;
    }
    return record(ids, error);
}

void Trainer::stop_recording() {
    std::lock_guard lock(impl_->mu);
    if (!impl_->step)
        return;
    impl_->abort_take();
    impl_->queue.clear();
    impl_->queue_pos = 0;
    impl_->refresh_sets();
    impl_->message = "Recording stopped; earlier takes are kept";
}

bool Trainer::forget(const std::string &step_id) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (!valid_id(step_id) || im.set_dir.empty())
        return false;
    std::error_code ec;
    const bool removed = fs::remove(im.set_dir / ("step_" + step_id + ".bin"), ec);
    fs::remove(im.set_dir / ("step_" + step_id + ".json"), ec);
    im.refresh_steps();
    im.refresh_sets();
    return removed;
}

void Trainer::offer_frames(const std::string &source, const StereoFrame &frames) {
    if (source != impl_->deps.face_source || !frames.left || !frames.left->data)
        return;
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (!im.step || !im.file)
        return;
    const uint64_t now = mono_ns();
    im.last_frame_ns = now;
    const double t = double(now - im.step_start_ns) * 1e-9 - routine_.prep_s;
    const auto label = step_label(routine_, *im.step, t);
    if (!label)
        return;   // tick() finishes the take.
    // The label vector.
    float labels[kShapeCount] = {};
    for (const auto &[shape, v] : im.step->targets) {
        const size_t i = shape_index(shape);
        if (i < kShapeCount)
            labels[i] = *label * v;
    }
    // The base model's current outputs.
    float base[kShapeCount];
    if (im.deps.raw)
        im.deps.raw->values(im.raw_values);
    for (size_t i = 0; i < kShapeCount; i++) {
        const int k = im.base_index[i];
        base[i] = k >= 0 && size_t(k) < im.raw_values.size() ? im.raw_values[size_t(k)].value : NAN;
    }
    for (auto &c : im.corr)
        if (c.shape < kShapeCount && std::isfinite(base[c.shape])) {
            const double x = base[c.shape], y = labels[c.shape];
            c.n++;
            c.sx += x;
            c.sy += y;
            c.sxx += x * x;
            c.syy += y * y;
            c.sxy += x * y;
        }
    // The image, resized to kImageSize x kImageSize.
    const Frame &f = *frames.left;
    im.image.resize(size_t(kImageSize) * kImageSize);
    img::resize_linear(img::View{f.data, f.width, f.height, f.stride ? f.stride : f.width},
                       img::Mut{im.image.data(), uint32_t(kImageSize), uint32_t(kImageSize), uint32_t(kImageSize)});
    const uint64_t t_ns = now;
    fwrite(&t_ns, sizeof(t_ns), 1, im.file);
    fwrite(labels, sizeof(float), kShapeCount, im.file);
    fwrite(base, sizeof(float), kShapeCount, im.file);
    fwrite(im.image.data(), 1, im.image.size(), im.file);
    im.samples++;
}

void Trainer::tick(uint64_t now) {
    const std::string base = impl_->deps.base_model ? impl_->deps.base_model() : std::string();
    std::string say;
    {
        std::lock_guard lock(impl_->mu);
        Impl &im = *impl_;
        im.base_now = base;
        if (im.step) {
            const double t = double(now - im.step_start_ns) * 1e-9;
            if (t >= routine_.prep_s + routine_.step_duration(*im.step)) {
                im.finish_take(now);   // The next step's prep is spoken on the next tick.
            } else {
                const Status::Phase p = im.phase_at(now, nullptr, nullptr);
                if (p != im.spoken) {
                    if (p == Status::Phase::Prep)
                        say = "prep";
                    else if (p == Status::Phase::Ramp)
                        say = "now";
                    else if (p == Status::Phase::Release)
                        say = "relax";
                    im.spoken = p;
                }
            }
        }
        // The CNN trainer's progress lines.
        if (im.cnn) {
            im.cnn_out_buf += im.cnn->read_stdout();
            size_t nl;
            while ((nl = im.cnn_out_buf.find('\n')) != std::string::npos) {
                const std::string line = im.cnn_out_buf.substr(0, nl);
                im.cnn_out_buf.erase(0, nl + 1);
                const json j = json::parse(line, nullptr, false);
                if (!j.is_object())
                    continue;
                const std::string ev = j.value("event", "");
                if (ev == "start") {
                    im.cnn_frames = j.value("samples", uint64_t(0));
                    im.cnn_text = "training on " + std::to_string(im.cnn_frames) + " frames";
                } else if (ev == "epoch") {
                    const int e = j.value("epoch", 0), n = std::max(1, j.value("epochs", 1));
                    im.cnn_progress = float(e) / float(n);
                    char buf[128];
                    snprintf(buf, sizeof(buf), "epoch %d/%d, loss %.4f, val %.4f", e, n, j.value("loss", 0.0),
                             j.value("val_loss", 0.0));
                    im.cnn_text = buf;
                } else if (ev == "done") {
                    im.cnn_progress = 1;
                    im.cnn_val_loss = j.value("val_loss", 0.0f);
                    im.cnn_text = "done, val loss " + std::to_string(im.cnn_val_loss).substr(0, 6);
                } else if (ev == "error") {
                    im.message = "Model training failed: " + j.value("message", std::string("?"));
                }
            }
            if (!im.cnn->running()) {
                const auto code = im.cnn->exit_code();
                const bool ok = code && *code == 0;
                if (ok) {
                    im.message = "Personal model trained and saved to the library; choose Use to run it";
                    LOG.info("training: personal model %s trained (%s)", im.cnn_id.c_str(), im.cnn_text.c_str());
                } else if (im.message.find("failed") == std::string::npos) {
                    im.message = "Model training stopped" +
                                 (code ? " (exit " + std::to_string(*code) + ")" : std::string(" (signal)"));
                }
                im.end_cnn(ok);
            }
        }
    }
    if (!say.empty())
        impl_->cue(say.c_str());
}

Status Trainer::status() const {
    std::lock_guard lock(impl_->mu);
    const Impl &im = *impl_;
    Status s;
    s.available = true;
    s.set = im.set;
    s.base_model = im.base_now;
    const uint64_t now = mono_ns();
    if (im.step) {
        s.phase = im.phase_at(now, &s.phase_left_s, &s.label);
        s.step_id = im.step->id;
        s.step_label = im.step->label;
        s.instruction = im.step->instruction;
        s.queue_pos = im.queue_pos + 1;
        s.queue_len = im.queue.size();
        s.frames_ok = now - im.last_frame_ns < kFramesTimeoutNs || s.phase == Status::Phase::Prep;
    }
    for (const auto &st : routine_.steps) {
        const auto it = im.steps.find(st.id);
        s.steps.push_back(it != im.steps.end() ? it->second : StepStatus{st.id, st.label, st.group});
    }
    s.sets = im.sets_cache;
    s.active_correction = im.correction_on && im.find_model(im.correction_model) ? im.correction_model : "";
    s.active_personal = im.active_personal();
    s.models = im.models_cache;
    for (auto &m : s.models) {
        m.active = m.id == (m.kind == "correction" ? s.active_correction : s.active_personal);
    }
    const std::string corr = im.latest("correction");
    s.correction_ready = !corr.empty();
    s.correction_active = im.correction_on;
    if (const ModelInfo *m = im.find_model(corr))
        s.correction_error = m->error_after;
    std::string why;
    if (im.deps.python.empty() || !fs::exists(im.deps.python))
        why = "Python with PyTorch not found (" + (im.deps.python.empty() ? std::string("not set") : im.deps.python) + ")";
    else if (!fs::exists(im.deps.script))
        why = "train_face.py not found";
    s.cnn_available = why.empty();
    s.cnn_unavailable = why;
    s.cnn_running = im.cnn != nullptr;
    s.cnn_progress = im.cnn_progress;
    s.cnn_text = im.cnn_text;
    s.cnn_model = im.latest("personal");
    s.message = im.message;
    return s;
}

void Trainer::set_correction_active(bool on, const std::string &model_id) {
    std::lock_guard lock(impl_->mu);
    impl_->correction_on = on;
    impl_->correction_model = on ? model_id : std::string();
}

// ---- The correction: ridge regression from the base outputs to the labels ------------------------------------------

namespace {

// Solves A x = b for a symmetric positive definite A (n x n, row-major) with Cholesky, in place. False if singular.
bool cholesky_solve(std::vector<double> &a, size_t n, std::vector<double> &b, size_t cols) {
    for (size_t j = 0; j < n; j++) {
        double d = a[j * n + j];
        for (size_t k = 0; k < j; k++)
            d -= a[j * n + k] * a[j * n + k];
        if (d <= 1e-12)
            return false;
        d = std::sqrt(d);
        a[j * n + j] = d;
        for (size_t i = j + 1; i < n; i++) {
            double s = a[i * n + j];
            for (size_t k = 0; k < j; k++)
                s -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = s / d;
        }
    }
    for (size_t c = 0; c < cols; c++) {
        for (size_t i = 0; i < n; i++) {   // L y = b
            double s = b[i * cols + c];
            for (size_t k = 0; k < i; k++)
                s -= a[i * n + k] * b[k * cols + c];
            b[i * cols + c] = s / a[i * n + i];
        }
        for (size_t i = n; i-- > 0;) {   // L^T x = y
            double s = b[i * cols + c];
            for (size_t k = i + 1; k < n; k++)
                s -= a[k * n + i] * b[k * cols + c];
            b[i * cols + c] = s / a[i * n + i];
        }
    }
    return true;
}

}

std::optional<Trainer::Trained> Trainer::train_correction(std::string *error) {
    const std::string base_now = impl_->deps.base_model ? impl_->deps.base_model() : std::string();
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        std::lock_guard lock(impl_->mu);
        impl_->message = "Correction: " + m;
        return std::optional<Trained>();
    };
    fs::path dir;
    std::string set;
    {
        std::lock_guard lock(impl_->mu);
        impl_->base_now = base_now;
        if (impl_->step)
            return fail("stop the recording first");
        dir = impl_->set_dir;
        set = impl_->set;
    }
    if (dir.empty())
        return fail("no recording set");
    // A correction adjusts the built-in face model's outputs, so it learns only from the takes recorded while that
    // model ran (a take of unknown model counts).
    std::vector<const Step *> used;
    size_t personal_takes = 0;
    for (const auto &st : routine_.steps) {
        if (!fs::exists(dir / ("step_" + st.id + ".bin")))
            continue;
        if (is_builtin(read_object(dir / ("step_" + st.id + ".json")).value("base_model", "")))
            used.push_back(&st);
        else
            personal_takes++;
    }
    if (used.empty() && personal_takes)
        return fail("corrections are for the built-in model; switch to it and record again");
    // The outputs are the shapes of the used steps only: a shape without a recorded step has label 0 in every frame,
    // and correcting it would switch it off. Every shape is an input.
    std::vector<size_t> outs;
    for (size_t i = 0; i < kShapeCount; i++)
        for (const Step *s : used)
            if (s->targets.count(face::kShapes[i]) && s->targets.at(face::kShapes[i]) != 0) {
                outs.push_back(i);
                break;
            }
    if (outs.empty())
        return fail("record at least one expression step (not only Neutral)");
    const size_t D = kShapeCount + 1, K = outs.size();
    std::vector<double> xtx(D * D, 0.0), xty(D * K, 0.0);
    size_t n = 0;
    std::vector<std::string> steps_used;
    std::vector<std::vector<float>> xs, ys;   // Kept for the error afterwards.
    for (const Step *st : used) {
        const fs::path p = dir / ("step_" + st->id + ".bin");
        FILE *f = fopen(p.c_str(), "rb");
        if (!f)
            continue;
        char magic[8];
        uint32_t wh[2];
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, kMagic, 8) != 0 || fread(wh, 4, 2, f) != 2) {
            fclose(f);
            continue;
        }
        const size_t img = size_t(wh[0]) * wh[1];
        steps_used.push_back(st->id);
        uint64_t t;
        float lab[kShapeCount], base[kShapeCount];
        while (fread(&t, 8, 1, f) == 1 && fread(lab, 4, kShapeCount, f) == kShapeCount &&
               fread(base, 4, kShapeCount, f) == kShapeCount && fseek(f, long(img), SEEK_CUR) == 0) {
            if (!std::all_of(base, base + kShapeCount, [](float v) { return std::isfinite(v); }))
                continue;
            double x[kShapeCount + 1];
            for (size_t i = 0; i < kShapeCount; i++)
                x[i] = base[i];
            x[kShapeCount] = 1.0;
            for (size_t a = 0; a < D; a++) {
                for (size_t b = 0; b < D; b++)
                    xtx[a * D + b] += x[a] * x[b];
                for (size_t k = 0; k < K; k++)
                    xty[a * K + k] += x[a] * lab[outs[k]];
            }
            xs.emplace_back(base, base + kShapeCount);
            std::vector<float> y(K);
            for (size_t k = 0; k < K; k++)
                y[k] = lab[outs[k]];
            ys.push_back(std::move(y));
            n++;
        }
        fclose(f);
    }
    if (steps_used.empty())
        return fail("no recorded steps");
    if (n < 100)
        return fail("not enough frames with face model values (" + std::to_string(n) +
                    "); is the face model running while recording?");
    // Ridge: shrink toward 0, scaled to the data, but not the bias.
    double tr = 0;
    for (size_t i = 0; i < kShapeCount; i++)
        tr += xtx[i * D + i];
    const double lambda = 0.02 * tr / double(kShapeCount) + 1e-6;
    for (size_t i = 0; i < kShapeCount; i++)
        xtx[i * D + i] += lambda;
    if (!cholesky_solve(xtx, D, xty, K))
        return fail("the recording does not have enough variation to solve");
    // The error before (the base output itself) and after.
    double err_before = 0, err_after = 0;
    for (size_t s = 0; s < xs.size(); s++)
        for (size_t k = 0; k < K; k++) {
            double v = xty[kShapeCount * K + k];
            for (size_t i = 0; i < kShapeCount; i++)
                v += xty[i * K + k] * xs[s][i];
            v = std::clamp(v, 0.0, 1.0);
            err_after += std::fabs(v - ys[s][k]);
            err_before += std::fabs(double(xs[s][outs[k]]) - ys[s][k]);
        }
    err_before /= double(xs.size() * K);
    err_after /= double(xs.size() * K);

    json inputs = json::array(), outputs = json::array(), weights = json::array();
    for (const char *s : face::kShapes)
        inputs.push_back(s);
    for (size_t k = 0; k < K; k++) {
        outputs.push_back(face::kShapes[outs[k]]);
        for (size_t i = 0; i < D; i++)
            weights.push_back(float(xty[i * K + k]));
    }

    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    ModelInfo m{im.new_model_id("c"), im.unique_model_name(Impl::default_model_name(set, "correction")), "correction", set,
                double(time(nullptr)), steps_used, n};
    m.base_model = "builtin";
    m.error_before = float(err_before);
    m.error_after = float(err_after);
    const json corr = {{"enabled", true}, {"session", set},       {"model", m.id},   {"inputs", inputs},
                       {"outputs", outputs}, {"weights", weights}, {"mix", 1.0},      {"out_min", 0.0},
                       {"out_max", 1.0}};
    std::error_code ec;
    fs::create_directories(im.library_dir() / m.id, ec);
    if (ec || !write_text(im.library_dir() / m.id / "correction.json", corr.dump()) || !im.save_model(m)) {
        fs::remove_all(im.library_dir() / m.id, ec);
        if (error)
            *error = "cannot save the correction to " + im.library_dir().string();
        im.message = "Correction: cannot save it";
        return std::nullopt;
    }
    im.refresh_library();
    char buf[200];
    snprintf(buf, sizeof(buf), "Correction trained on %zu frames: error %.3f -> %.3f", n, err_before, err_after);
    im.message = buf;
    if (personal_takes)
        im.message += personal_takes == 1 ? std::string("; 1 step recorded on a personal model was left out")
                                          : "; " + std::to_string(personal_takes) +
                                                " steps recorded on a personal model were left out";
    LOG.info("training: correction %s from set %s for %zu shapes from %zu frames, mean error %.3f -> %.3f",
             m.id.c_str(), set.c_str(), K, n, err_before, err_after);
    return Trained{m.id, corr};
}

bool Trainer::train_cnn(int epochs, std::string *error) {
    const Status st = status();
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        im.message = "Model: " + m;
        return false;
    };
    if (!st.cnn_available)
        return fail(st.cnn_unavailable);
    if (im.cnn)
        return fail("already training");
    if (im.step)
        return fail("stop the recording first");
    std::vector<std::string> recorded;
    for (const auto &s : st.steps)
        if (s.recorded)
            recorded.push_back(s.id);
    if (recorded.empty())
        return fail("record some steps first");
    const std::string id = im.new_model_id("p");
    const fs::path out = im.library_dir() / id;
    std::error_code ec;
    fs::create_directories(out, ec);
    std::vector<std::string> argv = {"nice", "-n", "15", im.deps.python, im.deps.script.string(),
                                     "--session", im.set_dir.string(), "--out", out.string(), "--threads", "4"};
    if (epochs > 0) {
        argv.push_back("--epochs");
        argv.push_back(std::to_string(epochs));
    }
    Process::Options opt;
    opt.stdout_pipe = true;
    opt.stderr_file = (out / "train.log").string();
    auto p = std::make_unique<Process>();
    std::string err;
    if (!p->spawn(argv, opt, &err)) {
        fs::remove_all(out, ec);
        return fail("cannot start Python: " + err);
    }
    im.cnn = std::move(p);
    im.cnn_id = id;
    im.cnn_set = im.set;
    im.cnn_steps = std::move(recorded);
    im.cnn_frames = 0;
    im.cnn_val_loss = 0;
    im.cnn_out_buf.clear();
    im.cnn_progress = 0;
    im.cnn_text = "starting";
    im.message = "Training a personal model from " + im.set + "; this takes a few minutes";
    LOG.info("training: started %s for %s from set %s", im.deps.script.c_str(), id.c_str(), im.set.c_str());
    return true;
}

void Trainer::cancel_cnn() {
    std::lock_guard lock(impl_->mu);
    if (impl_->cnn) {
        impl_->cnn->terminate(2000);
        impl_->end_cnn(false);
        impl_->cnn_text = "cancelled";
        impl_->message = "Model training cancelled";
    }
}

// ---- The model library ---------------------------------------------------------------------------------------------

std::vector<ModelInfo> Trainer::models() const { return status().models; }

std::optional<ModelInfo> Trainer::model(const std::string &id) const {
    for (auto &m : models())
        if (m.id == id)
            return m;
    return std::nullopt;
}

std::string Trainer::latest_model(const std::string &kind) const {
    std::lock_guard lock(impl_->mu);
    return impl_->latest(kind);
}

std::optional<json> Trainer::load_correction(const std::string &id, std::string *error) const {
    std::lock_guard lock(impl_->mu);
    const Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    if (!m || m->kind != "correction") {
        fail_with(error, "no correction " + id + " in the library");
        return std::nullopt;
    }
    json j = read_json(im.library_dir() / id / "correction.json");
    if (!j.is_object()) {
        fail_with(error, "cannot read the correction " + id);
        return std::nullopt;
    }
    j["enabled"] = true;
    j["model"] = id;
    return j;
}

std::optional<std::string> Trainer::install_personal(const std::string &id, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    const fs::path src = im.library_dir() / id / "personal.onnx", desc = im.library_dir() / id / "personal.json";
    if (!m || m->kind != "personal" || !fs::exists(src) || !fs::exists(desc)) {
        fail_with(error, "no personal model " + id + " in the library");
        return std::nullopt;
    }
    const std::string name = "personal-" + id + ".onnx";
    std::error_code ec;
    fs::create_directories(im.deps.models_dir, ec);
    fs::copy_file(src, im.deps.models_dir / name, fs::copy_options::overwrite_existing, ec);
    if (!ec)
        fs::copy_file(desc, im.deps.models_dir / ("personal-" + id + ".json"), fs::copy_options::overwrite_existing, ec);
    if (ec) {
        fail_with(error, "cannot copy the model: " + ec.message());
        return std::nullopt;
    }
    im.message = "Running the personal model " + m->name;
    return name;
}

bool Trainer::rename_model(const std::string &id, const std::string &name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    if (!m) {
        fail_with(error, "no model " + id + " in the library");
        return false;
    }
    if (name.empty() || name.size() > 80 ||
        std::any_of(name.begin(), name.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20; })) {
        fail_with(error, "a model name has 1 to 80 characters");
        return false;
    }
    ModelInfo copy = *m;
    copy.name = name;
    if (!im.save_model(copy)) {
        fail_with(error, "cannot save the name");
        return false;
    }
    im.refresh_library();
    return true;
}

bool Trainer::delete_model(const std::string &id, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    if (!m || !valid_set_name(id)) {
        fail_with(error, "no model " + id + " in the library");
        return false;
    }
    const std::string name = m->name;
    // The installed copy of a personal model goes too, unless it runs now.
    if (m->kind == "personal" && im.active_personal() != id) {
        std::error_code ec;
        fs::remove(im.deps.models_dir / ("personal-" + id + ".onnx"), ec);
        fs::remove(im.deps.models_dir / ("personal-" + id + ".json"), ec);
    }
    std::error_code ec;
    fs::remove_all(im.library_dir() / id, ec);
    if (ec) {
        fail_with(error, "cannot delete: " + ec.message());
        return false;
    }
    im.refresh_library();
    im.message = "Deleted " + name;
    LOG.info("training: deleted model %s", id.c_str());
    return true;
}

}
