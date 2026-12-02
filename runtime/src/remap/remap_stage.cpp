// The remap thread and the profile files.

#include "core/threading.h"
#include "remap/remap.h"
#include "remap/remap_internal.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <system_error>

namespace babble::remap {

namespace fs = std::filesystem;

// RemapStage ---------------------------------------------------------------------------------------------------------

RemapStage::RemapStage(const ExpressionState &raw, ExpressionState &mapped, ThreadSpec spec)
    : raw_(raw), mapped_(mapped), spec_(std::make_unique<ThreadSpec>(std::move(spec))) {}

RemapStage::~RemapStage() { stop(); }

void RemapStage::start() {
    if (thread_.joinable())
        return;
    stop_ = false;
    thread_ = start_thread(*spec_, [this] { run(); });
}

void RemapStage::stop() {
    stop_ = true;
    if (thread_.joinable())
        thread_.join();
}

void RemapStage::run() {
    ExpressionState::Snapshot snap;
    std::vector<Engine::Output> outputs;
    std::vector<std::pair<SignalId, Signal>> values;
    uint64_t seq = 0;
    while (!stop_) {
        const uint64_t now_seq = raw_.wait_update(seq, std::chrono::milliseconds(50));
        if (now_seq == seq || stop_)
            continue;
        raw_.snapshot(snap);
        seq = snap.seq;
        const uint64_t now_ns =
            uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count());
        values.clear();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            engine_.process(snap, now_ns, outputs);
            for (const auto &o : outputs) {
                auto it = mapped_ids_.find(o.name);
                if (it == mapped_ids_.end())
                    it = mapped_ids_.emplace(o.name, mapped_.add_signal(o.name)).first;
                values.emplace_back(it->second, o.mapped);
            }
            debug_.seq = snap.seq;
            debug_.t_ns = now_ns;
            debug_.outputs = outputs;
        }
        mapped_.update(values);
        updates_++;
    }
}

void RemapStage::set_profile(Profile p) {
    std::lock_guard<std::mutex> lock(mutex_);
    engine_.set_profile(std::move(p));
}

Profile RemapStage::profile() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return engine_.profile();
}

bool RemapStage::set_param(const ParamMap &p, std::string *error) {
    if (!detail::validate(p, error))
        return false;
    std::lock_guard<std::mutex> lock(mutex_);
    Profile prof = engine_.profile();
    auto it = std::find_if(prof.params.begin(), prof.params.end(), [&](const ParamMap &m) { return m.target == p.target; });
    if (it != prof.params.end())
        *it = p;
    else
        prof.params.push_back(p);
    engine_.set_profile(std::move(prof));
    return true;
}

bool RemapStage::remove_param(const std::string &target) {
    std::lock_guard<std::mutex> lock(mutex_);
    Profile prof = engine_.profile();
    const auto it = std::remove_if(prof.params.begin(), prof.params.end(),
                                   [&](const ParamMap &m) { return m.target == target; });
    if (it == prof.params.end())
        return false;
    prof.params.erase(it, prof.params.end());
    engine_.set_profile(std::move(prof));
    return true;
}

void RemapStage::set_bypass(bool on) {
    std::lock_guard<std::mutex> lock(mutex_);
    Profile prof = engine_.profile();
    prof.bypass = on;
    engine_.set_profile(std::move(prof));
}

void RemapStage::calibrate_begin(const std::vector<std::string> &targets) {
    std::lock_guard<std::mutex> lock(mutex_);
    engine_.calibrate_begin(targets);
}

std::vector<Engine::CalibrationResult> RemapStage::calibration() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return engine_.calibration();
}

std::vector<Engine::CalibrationResult> RemapStage::calibrate_end(bool apply) {
    std::lock_guard<std::mutex> lock(mutex_);
    return engine_.calibrate_end(apply);
}

bool RemapStage::calibrating() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return engine_.calibrating();
}

RemapStage::Debug RemapStage::debug() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return debug_;
}

// ProfileStore -------------------------------------------------------------------------------------------------------

namespace {

bool fail(std::string *error, const std::string &msg) {
    if (error)
        *error = msg;
    return false;
}

// Writes the file next to its final path and renames it, so a reader never sees a partial file.
bool write_atomic(const fs::path &path, const std::string &text, std::string *error) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec)
        return fail(error, "cannot create " + path.parent_path().string() + ": " + ec.message());
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << text;
        f.flush();
        if (!f)
            return fail(error, "cannot write " + tmp.string());
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return fail(error, "cannot rename " + tmp.string() + ": " + ec.message());
    }
    return true;
}

bool read_file(const fs::path &path, std::string &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

}

ProfileStore::ProfileStore(fs::path dir) : dir_(std::move(dir)) {}

bool ProfileStore::valid_name(const std::string &name) {
    if (name.empty() || name.size() > 64 || name[0] == '.')
        return false;
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ' ' || c == '_' ||
               c == '.' || c == '-';
    });
}

std::vector<std::string> ProfileStore::list() const {
    std::vector<std::string> out;
    std::error_code ec;
    for (fs::directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path &p = it->path();
        if (p.extension() != ".json" || !it->is_regular_file(ec))
            continue;
        const std::string name = p.stem().string();
        if (valid_name(name))
            out.push_back(name);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::optional<Profile> ProfileStore::load(const std::string &name, std::string *error) const {
    if (!valid_name(name)) {
        fail(error, "invalid profile name");
        return std::nullopt;
    }
    std::string text;
    if (!read_file(dir_ / (name + ".json"), text)) {
        fail(error, "profile " + name + " not found");
        return std::nullopt;
    }
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (j.is_discarded()) {
        fail(error, "profile " + name + ": invalid JSON");
        return std::nullopt;
    }
    std::string err;
    auto p = profile_from_json(j, &err);
    if (!p) {
        fail(error, "profile " + name + ": " + err);
        return std::nullopt;
    }
    p->name = name;   // The file name wins.
    return p;
}

bool ProfileStore::save(const Profile &p, std::string *error) const {
    if (!valid_name(p.name))
        return fail(error, "invalid profile name");
    return write_atomic(dir_ / (p.name + ".json"), to_json(p).dump(2) + "\n", error);
}

bool ProfileStore::remove(const std::string &name) const {
    if (!valid_name(name))
        return false;
    std::error_code ec;
    return fs::remove(dir_ / (name + ".json"), ec);
}

std::string ProfileStore::active() const {
    std::string text;
    if (!read_file(dir_ / "active.txt", text))
        return "default";
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' '))
        text.pop_back();
    return valid_name(text) ? text : "default";
}

bool ProfileStore::set_active(const std::string &name) const {
    if (!valid_name(name))
        return false;
    return write_atomic(dir_ / "active.txt", name + "\n", nullptr);
}

}
