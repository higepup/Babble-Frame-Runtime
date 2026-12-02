// Stand-in for runtime/src/osc_router until the real module is merged (deleted at integration). It sends plain
// signal mappings over UDP, records them in the Monitor and can listen for incoming OSC, so the web UI has data.
#include "osc_router/osc_router.h"

#include "core/clock.h"
#include "sink/osc.h"
#include "state/expression_state.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace babble::oscr {

using json = nlohmann::json;

const char *to_string(Group g) {
    switch (g) {
    case Group::All: return "all";
    case Group::Face: return "face";
    case Group::Eye: return "eye";
    }
    return "all";
}

std::optional<Group> group_from_string(const std::string &s) {
    if (s == "all")
        return Group::All;
    if (s == "face")
        return Group::Face;
    if (s == "eye")
        return Group::Eye;
    return std::nullopt;
}

Group classify(std::string_view s) {
    if (s.find("Eye") != s.npos || s.starts_with("Pupil") || s.starts_with("Gaze"))
        return Group::Eye;
    return Group::Face;
}

const char *to_string(ValueType t) { return t == ValueType::Bool ? "bool" : t == ValueType::Int ? "int" : "float"; }

std::optional<ValueType> value_type_from_string(const std::string &s) {
    if (s == "float")
        return ValueType::Float;
    if (s == "bool")
        return ValueType::Bool;
    if (s == "int")
        return ValueType::Int;
    return std::nullopt;
}

json to_json(const Mapping &m) {
    return {{"address", m.address}, {"expr", m.expr}, {"scale", m.scale}, {"offset", m.offset},
            {"type", to_string(m.type)}};
}

std::optional<Mapping> mapping_from_json(const json &j, std::string *error) {
    if (!j.is_object() || !j.contains("address")) {
        if (error)
            *error = "a mapping needs an address";
        return std::nullopt;
    }
    Mapping m;
    m.address = j.value("address", "");
    m.expr = j.value("expr", "");
    m.scale = j.value("scale", 1.f);
    m.offset = j.value("offset", 0.f);
    m.type = value_type_from_string(j.value("type", "float")).value_or(ValueType::Float);
    return m;
}

std::vector<LayoutInfo> layouts() {
    return {{"baballonia", "Baballonia", "The format of the VRCFT Babble module", "", 8888},
            {"vrcft_v2", "VRCFT v2", "VRChat avatar parameters (FT/v2 names)", "/avatar/parameters/FT/v2", 9000},
            {"etvr", "EyeTrackVR", "Legacy eye parameters", "/avatar/parameters", 9000},
            {"resonite", "Resonite", "Plain addresses for Resonite or other apps", "/babble", 9015},
            {"passthrough", "Passthrough", "Every signal as <prefix>/<name>", "/babble", 9000}};
}

std::vector<Mapping> layout_mappings(const std::string &id, Group group, const std::vector<std::string> &available) {
    std::vector<Mapping> out;
    auto add = [&](const std::string &addr, const std::string &expr) {
        const Group g = expr.find("Eye") != std::string::npos ? Group::Eye : Group::Face;
        if (group == Group::All || group == g)
            out.push_back({addr, expr});
    };
    if (id == "vrcft_v2") {
        add("{prefix}/JawOpen", "jawOpen");
        add("{prefix}/MouthSmileLeft", "mouthSmileLeft");
        add("{prefix}/MouthSmileRight", "mouthSmileRight");
        add("{prefix}/MouthClosed", "mouthClose");
        add("{prefix}/CheekPuffLeft", "cheekPuffLeft");
        add("{prefix}/TongueOut", "tongueOut");
        add("{prefix}/EyeLidLeft", "LeftEyeLid");
        add("{prefix}/EyeLidRight", "RightEyeLid");
        add("{prefix}/EyeLeftX", "LeftEyeX");
        add("{prefix}/EyeLeftY", "LeftEyeY");
        add("{prefix}/EyeRightX", "RightEyeX");
        add("{prefix}/EyeRightY", "RightEyeY");
        add("{prefix}/EyeLid", "avg(LeftEyeLid, RightEyeLid)");
    } else if (id == "etvr") {
        for (const char *n : {"LeftEyeX", "LeftEyeY", "RightEyeX", "RightEyeY", "LeftEyeLid", "RightEyeLid"})
            add(std::string("{prefix}/") + n, n);
    } else if (id == "baballonia" || id == "resonite" || id == "passthrough") {
        for (const auto &n : available) {
            const Group g = classify(n);
            if (group != Group::All && group != g)
                continue;
            if (id == "baballonia")
                out.push_back({"/" + n, n});
            else if (id == "resonite")
                out.push_back({std::string("{prefix}/") + (g == Group::Eye ? "eye/" : "face/") + n, n});
            else
                out.push_back({"{prefix}/" + n, n});
        }
    }
    return out;
}

json route_schema() {
    json layout_opts = json::array(), layout_labels = json::array();
    for (const auto &l : layouts()) {
        layout_opts.push_back(l.id);
        layout_labels.push_back(l.label);
    }
    layout_opts.push_back("custom");
    layout_labels.push_back("Custom");
    return json::array({
        {{"key", "label"}, {"label", "Label"}, {"group", "Route"}, {"kind", "text"}},
        {{"key", "enabled"}, {"label", "Enabled"}, {"group", "Route"}, {"kind", "bool"}},
        {{"key", "host"}, {"label", "Host"}, {"group", "Destination"}, {"kind", "text"}},
        {{"key", "port"}, {"label", "Port"}, {"group", "Destination"}, {"kind", "number"}, {"min", 1},
         {"max", 65535}, {"step", 1}},
        {{"key", "group"}, {"label", "Signals"}, {"group", "Destination"}, {"kind", "choice"},
         {"options", {"all", "face", "eye"}}, {"labels", {"All", "Face only", "Eye only"}}},
        {{"key", "layout"}, {"label", "Layout"}, {"group", "Layout"}, {"kind", "choice"}, {"options", layout_opts},
         {"labels", layout_labels}},
        {{"key", "prefix"}, {"label", "Prefix"}, {"group", "Layout"}, {"kind", "text"},
         {"hint", "Empty = the layout default"}},
        {{"key", "custom"}, {"label", "Mappings"}, {"group", "Layout"}, {"kind", "mappings"},
         {"hint", "The custom layout, or extra mappings for a built-in one"}},
        {{"key", "bundle"}, {"label", "Bundles"}, {"group", "Timing"}, {"kind", "bool"}},
        {{"key", "max_rate_hz"}, {"label", "Max rate (Hz)"}, {"group", "Timing"}, {"kind", "number"}, {"min", 0},
         {"max", 240}, {"step", 1}, {"hint", "0 = every update"}},
        {{"key", "only_changed"}, {"label", "Only changed"}, {"group", "Timing"}, {"kind", "bool"}},
        {{"key", "keepalive_s"}, {"label", "Keepalive (s)"}, {"group", "Timing"}, {"kind", "number"}, {"min", 0},
         {"max", 10}, {"step", 0.1}, {"show_if", {{"only_changed", true}}}},
    });
}

json to_json(const Route &r) {
    json custom = json::array();
    for (const auto &m : r.custom)
        custom.push_back(to_json(m));
    return {{"id", r.id}, {"label", r.label}, {"enabled", r.enabled}, {"host", r.host}, {"port", r.port},
            {"group", to_string(r.group)}, {"layout", r.layout}, {"custom", custom}, {"prefix", r.prefix},
            {"bundle", r.bundle}, {"max_rate_hz", r.max_rate_hz}, {"only_changed", r.only_changed},
            {"keepalive_s", r.keepalive_s}};
}

std::optional<Route> route_from_json(const json &j, std::string *error) {
    auto fail = [&](const char *m) {
        if (error)
            *error = m;
        return std::nullopt;
    };
    if (!j.is_object())
        return fail("a route is an object");
    try {
        Route r;
        r.id = j.value("id", "");
        if (r.id.empty() || !std::all_of(r.id.begin(), r.id.end(), [](char c) {
                return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
            }))
            return fail("id must be [a-z0-9_-]+");
        r.label = j.value("label", r.id);
        r.enabled = j.value("enabled", true);
        r.host = j.value("host", r.host);
        r.port = j.value("port", r.port);
        if (r.port < 1 || r.port > 65535)
            return fail("port must be 1..65535");
        auto g = group_from_string(j.value("group", "all"));
        if (!g)
            return fail("bad group");
        r.group = *g;
        r.layout = j.value("layout", r.layout);
        if (j.contains("custom"))
            for (const auto &m : j["custom"]) {
                auto mp = mapping_from_json(m, error);
                if (!mp)
                    return std::nullopt;
                r.custom.push_back(*mp);
            }
        r.prefix = j.value("prefix", "");
        r.bundle = j.value("bundle", false);
        r.max_rate_hz = j.value("max_rate_hz", 0.0);
        r.only_changed = j.value("only_changed", true);
        r.keepalive_s = j.value("keepalive_s", 1.0);
        return r;
    } catch (const std::exception &e) {
        if (error)
            *error = e.what();
        return std::nullopt;
    }
}

std::vector<Route> default_routes() {
    Route face;
    face.id = "vrchat_face";
    face.label = "VRChat face";
    face.group = Group::Face;
    face.layout = "vrcft_v2";
    Route eye = face;
    eye.id = "vrchat_eye";
    eye.label = "VRChat eye";
    eye.group = Group::Eye;
    eye.layout = "etvr";
    Route res;
    res.id = "resonite";
    res.label = "Resonite";
    res.enabled = false;
    res.port = 9015;
    res.layout = "resonite";
    return {face, eye, res};
}

// The monitor.

namespace {
void bump(Monitor::Entry &e, float v, uint64_t now) {
    if (e.last_ns && now > e.last_ns) {
        const double inst = 1e9 / double(now - e.last_ns);
        e.rate_hz = e.count < 2 ? inst : e.rate_hz * 0.95 + inst * 0.05;
    }
    e.last = v;
    e.count++;
    e.last_ns = now;
}
}

struct Monitor::Listener {
    int fd = -1;
    std::thread thread;
    std::atomic<bool> stop{false};
};

void Monitor::record(std::string_view sender, std::string_view dest, std::string_view address, float value,
                     std::string_view source) {
    const uint64_t now = mono_ns();
    std::string key = std::string(sender) + '\n' + std::string(dest) + '\n' + std::string(address);
    std::lock_guard lock(mutex_);
    auto &e = sent_[key];
    if (e.address.empty()) {
        e.sender = sender;
        e.dest = dest;
        e.address = address;
    }
    e.source = source;
    bump(e, value, now);
    if (now - recent_window_ns_ > 1'000'000'000ull) {
        recent_window_ns_ = now;
        recent_in_window_ = 0;
    }
    if (recent_in_window_++ < 50) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%.4f", value);
        recent_.push_back({now, false, std::string(sender), std::string(dest), std::string(address), buf});
        while (recent_.size() > 1000)
            recent_.pop_front();
    }
}

void Monitor::record_in(int port, std::string_view from, std::string_view address, std::string_view value, float f) {
    const uint64_t now = mono_ns();
    const std::string dest = ":" + std::to_string(port);
    std::string key = std::string(from) + '\n' + dest + '\n' + std::string(address);
    std::lock_guard lock(mutex_);
    auto &e = received_[key];
    if (e.address.empty()) {
        e.sender = from;
        e.dest = dest;
        e.address = address;
    }
    bump(e, f, now);
    if (recent_in_window_++ < 50)
        recent_.push_back({now, true, std::string(from), dest, std::string(address), std::string(value)});
    while (recent_.size() > 1000)
        recent_.pop_front();
}

std::vector<Monitor::Entry> Monitor::sent() const {
    std::lock_guard lock(mutex_);
    std::vector<Entry> out;
    for (const auto &[k, e] : sent_)
        out.push_back(e);
    return out;
}

std::vector<Monitor::Entry> Monitor::received() const {
    std::lock_guard lock(mutex_);
    std::vector<Entry> out;
    for (const auto &[k, e] : received_)
        out.push_back(e);
    return out;
}

std::vector<Monitor::Message> Monitor::recent(size_t max) const {
    std::lock_guard lock(mutex_);
    const size_t n = std::min(max, recent_.size());
    return std::vector<Message>(recent_.end() - long(n), recent_.end());
}

void Monitor::clear() {
    std::lock_guard lock(mutex_);
    sent_.clear();
    received_.clear();
    recent_.clear();
}

bool Monitor::listen(int port, std::string *error) {
    std::lock_guard lock(mutex_);
    if (listeners_.count(port))
        return true;
    auto l = std::make_unique<Listener>();
    l->fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (l->fd < 0 || bind(l->fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        if (error)
            *error = std::string("cannot bind udp ") + std::to_string(port) + ": " + strerror(errno);
        if (l->fd >= 0)
            close(l->fd);
        return false;
    }
    Listener *raw = l.get();
    l->thread = std::thread([this, raw, port] {
        uint8_t buf[4096];
        while (!raw->stop) {
            pollfd p{raw->fd, POLLIN, 0};
            if (poll(&p, 1, 100) <= 0)
                continue;
            sockaddr_in from{};
            socklen_t len = sizeof(from);
            const ssize_t n = recvfrom(raw->fd, buf, sizeof(buf), 0, reinterpret_cast<sockaddr *>(&from), &len);
            if (n <= 0)
                continue;
            char ip[INET_ADDRSTRLEN] = "?";
            inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
            const std::string src = std::string(ip) + ":" + std::to_string(ntohs(from.sin_port));
            // Parse one message (bundles are skipped by this stub): address, type tags, then the first argument.
            const size_t size = size_t(n);
            const size_t alen = strnlen(reinterpret_cast<char *>(buf), size);
            if (alen == 0 || alen >= size || buf[0] != '/')
                continue;
            const std::string address(reinterpret_cast<char *>(buf), alen);
            size_t off = (alen + 4) & ~size_t(3);
            if (off >= size || buf[off] != ',')
                continue;
            const size_t tlen = strnlen(reinterpret_cast<char *>(buf + off), size - off);
            const char tag = tlen > 1 ? char(buf[off + 1]) : 0;
            off += (tlen + 4) & ~size_t(3);
            float f = 0;
            std::string value;
            auto be32 = [&](size_t o) {
                return uint32_t(buf[o]) << 24 | uint32_t(buf[o + 1]) << 16 | uint32_t(buf[o + 2]) << 8 | buf[o + 3];
            };
            if (tag == 'f' && off + 4 <= size) {
                const uint32_t bits = be32(off);
                memcpy(&f, &bits, 4);
                char tmp[32];
                snprintf(tmp, sizeof(tmp), "%.4f", f);
                value = tmp;
            } else if (tag == 'i' && off + 4 <= size) {
                f = float(int32_t(be32(off)));
                value = std::to_string(int32_t(be32(off)));
            } else if (tag == 'T' || tag == 'F') {
                f = tag == 'T' ? 1.f : 0.f;
                value = tag == 'T' ? "true" : "false";
            } else {
                value = std::string("(") + (tag ? tag : '-') + ")";
            }
            record_in(port, src, address, value, f);
        }
    });
    listeners_[port] = std::move(l);
    return true;
}

void Monitor::unlisten(int port) {
    std::unique_ptr<Listener> l;
    {
        std::lock_guard lock(mutex_);
        auto it = listeners_.find(port);
        if (it == listeners_.end())
            return;
        l = std::move(it->second);
        listeners_.erase(it);
    }
    l->stop = true;
    if (l->thread.joinable())
        l->thread.join();
    close(l->fd);
}

std::vector<int> Monitor::listening() const {
    std::lock_guard lock(mutex_);
    std::vector<int> out;
    for (const auto &[p, l] : listeners_)
        out.push_back(p);
    return out;
}

Monitor::~Monitor() {
    for (int p : listening())
        unlisten(p);
}

Monitor &monitor() {
    static Monitor m;
    return m;
}

// The router.

struct RouterSink::Impl {
    const ExpressionState &state;
    std::string name;
    mutable std::mutex mutex;
    std::vector<Route> routes;
    std::map<std::string, RouteStatus> status;
    std::map<std::string, uint64_t> window_sent;
    uint64_t window_ns = 0;
    std::thread thread;
    std::atomic<bool> stop{false};
    int fd = -1;

    explicit Impl(const ExpressionState &s) : state(s) {}
    void run();
};

RouterSink::RouterSink(const json &cfg, SinkDeps deps) : impl_(std::make_unique<Impl>(deps.state)) {
    impl_->name = deps.name;
    if (cfg.contains("routes"))
        for (const auto &j : cfg["routes"])
            if (auto r = route_from_json(j))
                impl_->routes.push_back(*r);
    if (!cfg.contains("routes"))
        impl_->routes = default_routes();
}

RouterSink::~RouterSink() { stop(); }

bool RouterSink::start() {
    impl_->fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    impl_->stop = false;
    impl_->thread = std::thread([this] { impl_->run(); });
    return impl_->fd >= 0;
}

void RouterSink::stop() {
    impl_->stop = true;
    if (impl_->thread.joinable())
        impl_->thread.join();
    if (impl_->fd >= 0)
        close(impl_->fd);
    impl_->fd = -1;
}

bool RouterSink::set_option(const std::string &key, const json &value) {
    if (key != "routes" || !value.is_array())
        return false;
    std::vector<Route> rs;
    for (const auto &j : value)
        if (auto r = route_from_json(j))
            rs.push_back(*r);
    return set_routes(rs);
}

std::vector<Route> RouterSink::routes() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->routes;
}

bool RouterSink::set_routes(const std::vector<Route> &routes, std::string *error) {
    for (size_t i = 0; i < routes.size(); i++)
        for (size_t k = i + 1; k < routes.size(); k++)
            if (routes[i].id == routes[k].id) {
                if (error)
                    *error = "duplicate route id " + routes[i].id;
                return false;
            }
    std::lock_guard lock(impl_->mutex);
    impl_->routes = routes;
    impl_->status.clear();
    return true;
}

std::vector<RouterSink::RouteStatus> RouterSink::status() const {
    std::lock_guard lock(impl_->mutex);
    std::vector<RouteStatus> out;
    for (const auto &r : impl_->routes) {
        auto it = impl_->status.find(r.id);
        RouteStatus s = it != impl_->status.end() ? it->second : RouteStatus{};
        s.id = r.id;
        s.dest = r.host + ":" + std::to_string(r.port);
        s.active = r.enabled && impl_->fd >= 0;
        out.push_back(s);
    }
    return out;
}

void RouterSink::Impl::run() {
    uint64_t seq = 0;
    ExpressionState::Snapshot snap;
    uint8_t buf[512];
    while (!stop) {
        const uint64_t s = state.wait_update(seq, std::chrono::milliseconds(100));
        if (s == seq)
            continue;
        seq = s;
        state.snapshot(snap);
        std::map<std::string, float> values;
        std::vector<std::string> names;
        for (size_t i = 0; i < snap.names.size(); i++) {
            values[snap.names[i]] = snap.signals[i].value;
            if (!snap.names[i].empty() && snap.names[i][0] != '_')
                names.push_back(snap.names[i]);
        }
        std::lock_guard lock(mutex);
        const uint64_t now = mono_ns();
        const bool roll = now - window_ns > 1'000'000'000ull;
        for (const auto &r : routes) {
            auto &st = status[r.id];
            if (roll) {
                st.msgs_per_s = double(window_sent[r.id]) * 1e9 / double(now - window_ns);
                window_sent[r.id] = 0;
            }
            if (!r.enabled)
                continue;
            std::vector<Mapping> maps = r.layout == "custom" ? std::vector<Mapping>{}
                                                              : layout_mappings(r.layout, r.group, names);
            maps.insert(maps.end(), r.custom.begin(), r.custom.end());
            std::string prefix = r.prefix;
            if (prefix.empty())
                for (const auto &l : layouts())
                    if (l.id == r.layout)
                        prefix = l.default_prefix;
            sockaddr_in to{};
            to.sin_family = AF_INET;
            to.sin_port = htons(uint16_t(r.port));
            if (inet_pton(AF_INET, r.host.c_str(), &to.sin_addr) != 1) {
                st.error = "bad host";
                continue;
            }
            st.unresolved.clear();
            const std::string dest = r.host + ":" + std::to_string(r.port);
            for (const auto &m : maps) {
                float v = 0;
                // This stub evaluates plain signals, numbers and avg(a, b).
                if (auto it = values.find(m.expr); it != values.end()) {
                    v = it->second;
                } else if (m.expr.starts_with("avg(") && m.expr.find(',') != std::string::npos) {
                    const auto comma = m.expr.find(',');
                    auto a = values.find(m.expr.substr(4, comma - 4));
                    std::string bn = m.expr.substr(comma + 1, m.expr.size() - comma - 2);
                    bn.erase(0, bn.find_first_not_of(' '));
                    auto b = values.find(bn);
                    if (a == values.end() || b == values.end()) {
                        st.unresolved.push_back(m.expr);
                        continue;
                    }
                    v = (a->second + b->second) / 2;
                } else {
                    char *end = nullptr;
                    v = std::strtof(m.expr.c_str(), &end);
                    if (m.expr.empty() || *end) {
                        st.unresolved.push_back(m.expr);
                        continue;
                    }
                }
                v = v * m.scale + m.offset;
                std::string addr = m.address;
                if (auto p = addr.find("{prefix}"); p != std::string::npos)
                    addr.replace(p, 8, prefix);
                const size_t n = osc::encode_float(addr, v, buf, sizeof(buf));
                if (n && sendto(fd, buf, n, 0, reinterpret_cast<sockaddr *>(&to), sizeof(to)) == ssize_t(n)) {
                    st.sent++;
                    window_sent[r.id]++;
                    monitor().record(r.id, dest, addr, v, m.expr);
                } else {
                    st.errors++;
                    st.error = strerror(errno);
                }
            }
        }
        if (roll)
            window_ns = now;
    }
}

}
