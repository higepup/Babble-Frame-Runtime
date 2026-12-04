#include "web/web_ui.h"

#include "core/clock.h"
#include "core/log.h"
#include "core/metrics.h"
#include "model/onnx_runner.h"
#include "osc_router/osc_router.h"
#include "remap/remap.h"
#include "state/expression_state.h"
#include "web/assets.h"
#include "web/http.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <sstream>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
const babble::log::Logger LOG("web");
}

namespace babble::web {

using json = nlohmann::json;
using http::Request;

namespace {

constexpr uint64_t kIdleTimeoutNs = 15'000'000'000ull;      // A keep-alive connection with no request.
constexpr uint64_t kRequestTimeoutNs = 10'000'000'000ull;   // A request that is not complete yet.
constexpr uint64_t kSendStallNs = 10'000'000'000ull;        // A client that takes no data at all.

// Rounds to 4 decimals so that the JSON stays short (nlohmann prints the shortest exact form).
double r4(float v) {
    if (!std::isfinite(v))
        return 0;
    return std::round(double(v) * 1e4) / 1e4;
}

json error_json(const std::string &msg) { return json{{"error", msg}}; }

// Sends all bytes. Gives up when `stop` is set, the peer is gone, or the peer takes nothing for kSendStallNs.
bool send_all(int fd, const void *data, size_t size, const std::atomic<bool> &stop) {
    const auto *p = static_cast<const uint8_t *>(data);
    uint64_t progress_ns = mono_ns();
    while (size) {
        if (stop)
            return false;
        const ssize_t n = ::send(fd, p, size, MSG_NOSIGNAL);
        if (n > 0) {
            p += n;
            size -= size_t(n);
            progress_ns = mono_ns();
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            if (mono_ns() - progress_ns > kSendStallNs)
                return false;
        } else {
            return false;
        }
    }
    return true;
}

bool send_str(int fd, std::string_view s, const std::atomic<bool> &stop) {
    return send_all(fd, s.data(), s.size(), stop);
}

// Sleeps until `until_ns` in short steps and returns false if `stop` is set meanwhile.
bool sleep_until(uint64_t until_ns, const std::atomic<bool> &stop) {
    while (!stop) {
        const uint64_t now = mono_ns();
        if (now >= until_ns)
            return true;
        sleep_ns(std::min<uint64_t>(until_ns - now, 20'000'000ull));
    }
    return false;
}

bool token_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size())
        return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); i++)
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

int int_param(const Request &r, const std::string &name, int def, int lo, int hi) {
    const std::string v = r.param(name);
    if (v.empty())
        return def;
    char *end = nullptr;
    const long n = std::strtol(v.c_str(), &end, 10);
    if (end == v.c_str())
        return def;
    return int(std::clamp<long>(n, lo, hi));
}

// Encodes one OSC message with a float, int or bool argument for the test sender.
std::vector<uint8_t> osc_message(const std::string &address, const std::string &type, float value) {
    std::vector<uint8_t> out;
    auto put_str = [&](const std::string &s) {
        out.insert(out.end(), s.begin(), s.end());
        out.push_back(0);
        while (out.size() % 4)
            out.push_back(0);
    };
    auto put_u32 = [&](uint32_t v) {
        for (int i = 3; i >= 0; i--)
            out.push_back(uint8_t(v >> (8 * i)));
    };
    put_str(address);
    if (type == "bool") {
        put_str(value >= 0.5f ? ",T" : ",F");
    } else if (type == "int") {
        put_str(",i");
        put_u32(uint32_t(int32_t(std::lround(value))));
    } else {
        put_str(",f");
        uint32_t bits;
        memcpy(&bits, &value, 4);
        put_u32(bits);
    }
    return out;
}

json entry_json(const oscr::Monitor::Entry &e, uint64_t now) {
    return {{"sender", e.sender},
            {"dest", e.dest},
            {"address", e.address},
            {"source", e.source},
            {"last", r4(e.last)},
            {"count", e.count},
            {"rate_hz", std::round(e.rate_hz * 10) / 10},
            {"age_ms", e.last_ns && now > e.last_ns ? (now - e.last_ns) / 1'000'000 : 0}};
}

json calib_json(const std::vector<remap::Engine::CalibrationResult> &res, bool calibrating) {
    json list = json::array();
    for (const auto &c : res)
        list.push_back({{"target", c.target}, {"min", r4(c.min)}, {"max", r4(c.max)}, {"samples", c.samples},
                        {"p5", r4(c.p5)}, {"p20", r4(c.p20)}, {"p50", r4(c.p50)}, {"p80", r4(c.p80)},
                        {"p95", r4(c.p95)}});
    return {{"calibrating", calibrating}, {"results", list}};
}

}

WebOptions web_options(const nlohmann::json &cfg) {
    WebOptions o;
    const json &w = cfg.is_object() && cfg.contains("web") && cfg["web"].is_object() ? cfg["web"] : cfg;
    if (!w.is_object())
        return o;
    o.bind = w.value("bind", o.bind);
    o.port = std::clamp(w.value("port", o.port), 0, 65535);
    o.token = w.value("token", o.token);
    o.max_clients = std::clamp(w.value("max_clients", o.max_clients), 1, 256);
    o.static_dir = w.value("static_dir", o.static_dir);
    return o;
}

struct WebUi::Impl {
    WebOptions opt;
    WebDeps deps;
    ThreadSpec spec;
    http::Limits limits;

    int listen_fd = -1;
    int bound_port = 0;
    uint64_t start_ns = 0;
    std::atomic<bool> stopping{false};
    std::thread acceptor;

    struct Conn {
        int fd = -1;
        std::string peer;
        std::thread thread;
        std::atomic<bool> done{false};
    };
    std::mutex conns_mutex;
    std::list<std::unique_ptr<Conn>> conns;

    // Request handling. Each handler returns true to keep the connection open.
    void accept_loop();
    void serve(Conn &c);
    bool handle(Conn &c, const Request &r);
    bool handle_api(Conn &c, const Request &r);
    bool handle_static(Conn &c, const Request &r);

    bool reply(Conn &c, const Request &r, int status, std::string_view type, std::string_view body,
               const std::vector<std::pair<std::string, std::string>> &extra = {});
    bool reply_json(Conn &c, const Request &r, int status, const json &j);
    bool unavailable(Conn &c, const Request &r, const char *what);

    json values_json(std::vector<std::string> *names);
    json info_json();

    bool api_remap(Conn &c, const Request &r, const json &body);
    bool api_osc(Conn &c, const Request &r, const json &body);
    bool api_camera(Conn &c, const Request &r);
    bool stream_events(Conn &c, const Request &r);
    bool stream_mjpeg(Conn &c, const Request &r, const std::string &view);
};

bool WebUi::Impl::reply(Conn &c, const Request &r, int status, std::string_view type, std::string_view body,
                        const std::vector<std::pair<std::string, std::string>> &extra) {
    std::string out = http::response_head(status, type, body.size(), r.keep_alive, extra);
    if (r.method != "HEAD")
        out.append(body);
    return send_str(c.fd, out, stopping) && r.keep_alive;
}

bool WebUi::Impl::reply_json(Conn &c, const Request &r, int status, const json &j) {
    return reply(c, r, status, "application/json", j.dump(-1, ' ', false, json::error_handler_t::replace),
                 {{"Cache-Control", "no-store"}});
}

bool WebUi::Impl::unavailable(Conn &c, const Request &r, const char *what) {
    return reply_json(c, r, 503, error_json(std::string(what) + " is not available in this runtime"));
}

void WebUi::Impl::accept_loop() {
    while (!stopping) {
        pollfd p{listen_fd, POLLIN, 0};
        if (poll(&p, 1, 200) <= 0)
            continue;
        sockaddr_in from{};
        socklen_t len = sizeof(from);
        const int fd = accept4(listen_fd, reinterpret_cast<sockaddr *>(&from), &len, SOCK_CLOEXEC);
        if (fd < 0)
            continue;
        char ip[INET_ADDRSTRLEN] = "?";
        inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
        std::lock_guard lock(conns_mutex);
        // Join the finished connections first, so their slots are free again.
        for (auto it = conns.begin(); it != conns.end();) {
            if ((*it)->done) {
                if ((*it)->thread.joinable())
                    (*it)->thread.join();
                it = conns.erase(it);
            } else {
                ++it;
            }
        }
        if (int(conns.size()) >= opt.max_clients) {
            LOG.warn("refusing %s: already %d clients", ip, int(conns.size()));
            const std::string body = error_json("too many clients").dump();
            const std::string out = http::response_head(503, "application/json", body.size(), false) + body;
            timeval tv{0, 200'000};
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            (void)::send(fd, out.data(), out.size(), MSG_NOSIGNAL);
            close(fd);
            continue;
        }
        auto conn = std::make_unique<Conn>();
        conn->fd = fd;
        conn->peer = std::string(ip) + ":" + std::to_string(ntohs(from.sin_port));
        Conn *raw = conn.get();
        ThreadSpec cs = spec;
        cs.name = "bbl-webc";
        conn->thread = start_thread(cs, [this, raw] { serve(*raw); });
        conns.push_back(std::move(conn));
    }
}

void WebUi::Impl::serve(Conn &c) {
    int one = 1;
    setsockopt(c.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    timeval tv{0, 200'000};   // The send timeout lets send_all() check the stop flag.
    setsockopt(c.fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string buf;
    uint64_t since_ns = mono_ns();
    char chunk[16384];
    while (!stopping) {
        if (!buf.empty()) {
            Request req;
            size_t used = 0;
            std::string err;
            const http::Parse p = http::parse_request(buf, &req, &used, limits, &err);
            if (p == http::Parse::Ok) {
                buf.erase(0, used);
                since_ns = mono_ns();
                if (!handle(c, req))
                    break;
                continue;
            }
            if (p != http::Parse::Incomplete) {
                Request bad;
                bad.keep_alive = false;
                const bool head_too_big = p == http::Parse::TooLarge && err.find("header") != std::string::npos;
                const int status = p == http::Parse::Bad ? 400 : head_too_big ? 431 : 413;
                reply_json(c, bad, status, error_json(err));
                break;
            }
        }
        pollfd pfd{c.fd, POLLIN, 0};
        const int n = poll(&pfd, 1, 200);
        if (n == 0) {
            if (mono_ns() - since_ns > (buf.empty() ? kIdleTimeoutNs : kRequestTimeoutNs))
                break;
            continue;
        }
        if (n < 0 && errno == EINTR)
            continue;
        const ssize_t got = n > 0 ? ::recv(c.fd, chunk, sizeof(chunk), 0) : -1;
        if (got <= 0)
            break;
        buf.append(chunk, size_t(got));
    }
    std::lock_guard lock(conns_mutex);
    close(c.fd);
    c.fd = -1;
    c.done = true;
}

bool WebUi::Impl::handle(Conn &c, const Request &r) {
    if (r.path == "/api" || r.path.rfind("/api/", 0) == 0) {
        if (!opt.token.empty()) {
            std::string t = r.param("token");
            if (t.empty())
                t = r.header("x-babble-token");
            if (!token_equal(t, opt.token))
                return reply_json(c, r, 401, error_json("missing or wrong token"));
        }
        try {
            return handle_api(c, r);
        } catch (const std::exception &e) {
            // A json type error from a bad body ends up here.
            return reply_json(c, r, 400, error_json(e.what()));
        }
    }
    if (r.method != "GET" && r.method != "HEAD")
        return reply_json(c, r, 405, error_json("method not allowed"));
    return handle_static(c, r);
}

bool WebUi::Impl::handle_static(Conn &c, const Request &r) {
    std::string rel;
    if (r.path == "/" || r.path == "/index.html")
        rel = "index.html";
    else if (r.path.rfind("/static/", 0) == 0)
        rel = r.path.substr(8);
    else
        return reply_json(c, r, 404, error_json("not found"));
    if (!http::safe_relative_path(rel))
        return reply_json(c, r, 404, error_json("not found"));
    const std::vector<std::pair<std::string, std::string>> extra = {{"Cache-Control", "no-cache"},
                                                                    {"X-Content-Type-Options", "nosniff"}};
    if (!opt.static_dir.empty()) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path base = fs::canonical(opt.static_dir, ec);
        if (!ec) {
            const fs::path file = fs::weakly_canonical(base / rel, ec);
            // Symlinks that point out of the directory are refused too.
            const auto [b, f] = std::mismatch(base.begin(), base.end(), file.begin(), file.end());
            if (!ec && b == base.end() && fs::is_regular_file(file, ec)) {
                std::ifstream in(file, std::ios::binary);
                std::ostringstream ss;
                ss << in.rdbuf();
                return reply(c, r, 200, http::mime_type(rel), ss.str(), extra);
            }
        }
    }
    if (const Asset *a = find_asset(rel))
        return reply(c, r, 200, http::mime_type(rel),
                     std::string_view(reinterpret_cast<const char *>(a->data), a->size), extra);
    return reply_json(c, r, 404, error_json("not found"));
}

json WebUi::Impl::values_json(std::vector<std::string> *names) {
    json raw = json::array(), mapped = json::array(), has = json::array(), trace = json::array();
    names->clear();
    json j;
    if (deps.remap) {
        const remap::RemapStage::Debug d = deps.remap->debug();
        j["seq"] = d.seq;
        j["t_ns"] = d.t_ns;
        for (const auto &o : d.outputs) {
            names->push_back(o.name);
            raw.push_back(r4(o.raw.value));
            mapped.push_back(r4(o.mapped.value));
            has.push_back(o.has_map ? 1 : 0);
            const remap::Trace &t = o.trace;
            trace.push_back({r4(t.source), r4(t.normalized), r4(t.deadzoned), r4(t.curved), r4(t.gained),
                             r4(t.output), r4(t.smoothed), r4(t.final)});
        }
        j["calibrating"] = deps.remap->calibrating();
    } else {
        ExpressionState::Snapshot rs, ms;
        if (deps.raw)
            deps.raw->snapshot(rs);
        if (deps.mapped)
            deps.mapped->snapshot(ms);
        std::map<std::string, float> mv;
        for (size_t i = 0; i < ms.names.size(); i++)
            mv[ms.names[i]] = ms.signals[i].value;
        uint64_t t = 0;
        for (size_t i = 0; i < rs.names.size(); i++) {
            names->push_back(rs.names[i]);
            raw.push_back(r4(rs.signals[i].value));
            const auto it = mv.find(rs.names[i]);
            mapped.push_back(r4(it != mv.end() ? it->second : rs.signals[i].value));
            has.push_back(0);
            t = std::max(t, rs.signals[i].t_ns);
        }
        for (size_t i = 0; i < ms.names.size(); i++) {
            if (deps.raw && std::find(rs.names.begin(), rs.names.end(), ms.names[i]) != rs.names.end())
                continue;
            names->push_back(ms.names[i]);
            raw.push_back(r4(ms.signals[i].value));
            mapped.push_back(r4(ms.signals[i].value));
            has.push_back(0);
            t = std::max(t, ms.signals[i].t_ns);
        }
        j["seq"] = rs.seq + ms.seq;
        j["t_ns"] = t;
        j["calibrating"] = false;
    }
    j["raw"] = std::move(raw);
    j["mapped"] = std::move(mapped);
    j["has_map"] = std::move(has);
    j["trace"] = std::move(trace);
    return j;
}

json WebUi::Impl::info_json() {
    json j;
    j["version"] = deps.version;
    j["profile"] = deps.profile;
    j["uptime_s"] = double(mono_ns() - start_ns) / 1e9;
    j["signals"] = {{"raw", deps.raw ? deps.raw->count() : 0}, {"mapped", deps.mapped ? deps.mapped->count() : 0}};
    j["features"] = {{"values", deps.remap || deps.raw || deps.mapped},
                     {"remap", deps.remap != nullptr},
                     {"profiles", deps.remap && deps.profiles},
                     {"router", deps.router != nullptr},
                     {"monitor", deps.monitor != nullptr},
                     {"camera", deps.preview != nullptr},
                     {"stats", deps.stats != nullptr},
                     {"logs", bool(deps.recent_logs)},
                     {"settings", bool(deps.list_settings)},
                     {"apply_settings", bool(deps.apply_setting)}};
    j["token_required"] = !opt.token.empty();
    if (deps.runtime_status)
        j["runtime"] = deps.runtime_status();
    return j;
}

bool WebUi::Impl::handle_api(Conn &c, const Request &r) {
    const std::string &p = r.path;
    const bool get = r.method == "GET" || r.method == "HEAD";
    json body;
    if (!r.body.empty()) {
        body = json::parse(r.body, nullptr, false);
        if (body.is_discarded())
            return reply_json(c, r, 400, error_json("the body is not valid JSON"));
    }
    auto method_not_allowed = [&] { return reply_json(c, r, 405, error_json("method not allowed")); };

    if (p == "/api/info")
        return get ? reply_json(c, r, 200, info_json()) : method_not_allowed();
    if (p == "/api/values") {
        if (!get)
            return method_not_allowed();
        if (!deps.remap && !deps.raw && !deps.mapped)
            return unavailable(c, r, "tracking values");
        std::vector<std::string> names;
        json j = values_json(&names);
        j["names"] = names;
        return reply_json(c, r, 200, j);
    }
    if (p == "/api/stream") {
        if (!get)
            return method_not_allowed();
        if (!deps.remap && !deps.raw && !deps.mapped)
            return unavailable(c, r, "tracking values");
        return stream_events(c, r);
    }
    if (p == "/api/remap" || p.rfind("/api/remap/", 0) == 0)
        return api_remap(c, r, body);
    if (p.rfind("/api/osc/", 0) == 0)
        return api_osc(c, r, body);
    if (p == "/api/camera" || p.rfind("/api/camera/", 0) == 0)
        return api_camera(c, r);
    if (p == "/api/stats") {
        if (!get)
            return method_not_allowed();
        if (!deps.stats)
            return unavailable(c, r, "stats");
        return reply(c, r, 200, "text/plain; charset=utf-8", deps.stats->render(), {{"Cache-Control", "no-store"}});
    }
    if (p == "/api/logs") {
        if (!get)
            return method_not_allowed();
        if (!deps.recent_logs)
            return unavailable(c, r, "the log");
        return reply_json(c, r, 200, {{"lines", deps.recent_logs(size_t(int_param(r, "n", 200, 1, 5000)))}});
    }
    if (p == "/api/train") {
        if (!deps.train_status)
            return unavailable(c, r, "training");
        if (get)
            return reply_json(c, r, 200, deps.train_status());
        if (r.method != "POST")
            return method_not_allowed();
        if (!body.is_object() || !body.contains("action") || !body["action"].is_string())
            return reply_json(c, r, 400, error_json("expected {\"action\": ...}"));
        const std::string err = deps.train_action(body["action"].get<std::string>());
        if (!err.empty())
            return reply_json(c, r, 400, error_json(err));
        return reply_json(c, r, 200, {{"ok", true}});
    }
    if (p == "/api/eyecal") {
        if (!deps.eyecal_status || !deps.train_action)
            return unavailable(c, r, "eye calibration");
        if (get)
            return reply_json(c, r, 200, deps.eyecal_status());
        if (r.method != "POST")
            return method_not_allowed();
        if (!body.is_object() || !body.contains("action") || !body["action"].is_string() ||
            body["action"].get<std::string>().rfind("eye_", 0) != 0)
            return reply_json(c, r, 400, error_json("expected {\"action\": \"eye_...\"}"));
        const std::string err = deps.train_action(body["action"].get<std::string>());
        if (!err.empty())
            return reply_json(c, r, 400, error_json(err));
        return reply_json(c, r, 200, {{"ok", true}});
    }
    if (p == "/api/models") {
        if (!get)
            return method_not_allowed();
        if (deps.models_dir.empty())
            return unavailable(c, r, "custom models");
        json files = json::array();
        std::error_code ec;
        for (std::filesystem::directory_iterator it(deps.models_dir, ec), end; !ec && it != end; it.increment(ec)) {
            const auto &path = it->path();
            std::string ext = path.extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) { return char(std::tolower(ch)); });
            if ((ext != ".onnx" && ext != ".pte") || !it->is_regular_file(ec))
                continue;
            std::filesystem::path side = path;
            side.replace_extension(".json");
            files.push_back({{"name", path.filename().string()},
                             {"type", ext == ".onnx" ? "onnx" : "pte"},
                             {"size", it->file_size(ec)},
                             {"description", std::filesystem::is_regular_file(side, ec)}});
        }
        std::sort(files.begin(), files.end(), [](const json &a, const json &b) { return a["name"] < b["name"]; });
        std::string why, version;
        const bool onnx = OnnxRunner::available(&why, &version);
        json face = nullptr;
        if (deps.runtime_status) {
            const json st = deps.runtime_status();
            if (st.contains("pipelines") && st["pipelines"].contains("face"))
                face = st["pipelines"]["face"].value("info", json());
        }
        return reply_json(c, r, 200,
                          {{"dir", deps.models_dir.string()},
                           {"files", files},
                           {"onnx", {{"available", onnx}, {"version", version}, {"error", onnx ? "" : why}}},
                           {"face", face}});
    }
    if (p == "/api/settings") {
        if (get) {
            if (!deps.list_settings)
                return unavailable(c, r, "live settings");
            return reply_json(c, r, 200, {{"settings", deps.list_settings()}});
        }
        if (r.method != "POST")
            return method_not_allowed();
        if (!deps.apply_setting)
            return unavailable(c, r, "live settings");
        if (!body.is_object() || !body.contains("id") || !body["id"].is_string() || !body.contains("value"))
            return reply_json(c, r, 400, error_json("expected {\"id\": ..., \"value\": ...}"));
        const std::string err = deps.apply_setting(body["id"].get<std::string>(), body["value"]);
        if (!err.empty())
            return reply_json(c, r, 400, error_json(err));
        return reply_json(c, r, 200, {{"ok", true}});
    }
    return reply_json(c, r, 404, error_json("no such endpoint: " + p));
}

bool WebUi::Impl::api_remap(Conn &c, const Request &r, const json &body) {
    const std::string &p = r.path;
    const bool get = r.method == "GET" || r.method == "HEAD";
    auto bad = [&](const std::string &msg) { return reply_json(c, r, 400, error_json(msg)); };
    auto method_not_allowed = [&] { return reply_json(c, r, 405, error_json("method not allowed")); };

    // These two only need the remap library, not a running stage.
    if (p == "/api/remap/preview") {
        if (r.method != "POST")
            return method_not_allowed();
        if (!body.is_object() || !body.contains("param"))
            return bad("expected {\"param\": ParamMap, \"n\": 64}");
        std::string err;
        const auto pm = remap::param_from_json(body["param"], &err);
        if (!pm)
            return bad(err.empty() ? "bad param" : err);
        const int n = std::clamp(body.value("n", 64), 2, 1024);
        // Cover the input range and the natural range of the signal, so a narrowed input range shows its clamping.
        const float nat_lo = remap::is_signed_signal(pm->target) ? -1.f : 0.f;
        const float lo = std::min({pm->in_min, pm->in_max, nat_lo}), hi = std::max({pm->in_min, pm->in_max, 1.f});
        json pts = json::array();
        for (int i = 0; i < n; i++) {
            const float x = lo + (hi - lo) * float(i) / float(n - 1);
            pts.push_back({r4(x), r4(remap::shape(*pm, x))});
        }
        const json xr = {r4(lo), r4(hi)};
        const json yr = {r4(std::min(pm->out_min, pm->out_max)), r4(std::max(pm->out_min, pm->out_max))};
        return reply_json(c, r, 200, {{"points", pts}, {"x_range", xr}, {"y_range", yr}});
    }
    if (p == "/api/remap/default") {
        if (!get)
            return method_not_allowed();
        const std::string target = r.param("target");
        if (target.empty())
            return bad("missing target");
        return reply_json(c, r, 200, remap::to_json(remap::default_for(target)));
    }

    if (!deps.remap)
        return unavailable(c, r, "remapping");
    remap::RemapStage &rs = *deps.remap;

    if (p == "/api/remap") {
        if (get) {
            json j = {{"profile", remap::to_json(rs.profile())},
                      {"schema", remap::param_schema()},
                      {"eye_link_schema", remap::eye_link_schema()},
                      {"eye_link_default", remap::to_json(remap::EyeLink{})},
                      {"eye_link_recommended", remap::to_json(remap::recommended_eye_link())},
                      {"calibrating", rs.calibrating()}};
            if (deps.profiles)
                j["active"] = deps.profiles->active();
            return reply_json(c, r, 200, j);
        }
        if (r.method != "PUT")
            return method_not_allowed();
        std::string err;
        auto prof = remap::profile_from_json(body, &err);
        if (!prof)
            return bad(err.empty() ? "bad profile" : err);
        if (!body.contains("name"))
            prof->name = rs.profile().name;
        rs.set_profile(*prof);
        return reply_json(c, r, 200, {{"ok", true}, {"profile", remap::to_json(rs.profile())}});
    }
    if (p == "/api/remap/param") {
        if (r.method == "PUT" || r.method == "POST") {
            std::string err;
            auto pm = remap::param_from_json(body, &err);
            if (!pm)
                return bad(err.empty() ? "bad param" : err);
            if (pm->target.empty())
                return bad("missing target");
            if (!rs.set_param(*pm, &err))
                return bad(err.empty() ? "the remap stage refused the param" : err);
            return reply_json(c, r, 200, {{"ok", true}, {"param", remap::to_json(*pm)}});
        }
        if (r.method == "DELETE") {
            const std::string target = r.param("target");
            if (target.empty())
                return bad("missing target");
            const bool removed = rs.remove_param(target);
            return reply_json(c, r, removed ? 200 : 404, {{"ok", removed}});
        }
        return method_not_allowed();
    }
    if (p == "/api/remap/eye_link") {
        if (get)
            return reply_json(c, r, 200, remap::to_json(rs.profile().eye_link));
        if (r.method != "PUT" && r.method != "POST")
            return method_not_allowed();
        std::string err;
        auto link = remap::eye_link_from_json(body, &err);
        if (!link)
            return bad(err.empty() ? "bad eye link" : err);
        remap::Profile prof = rs.profile();
        prof.eye_link = *link;
        rs.set_profile(std::move(prof));
        return reply_json(c, r, 200, {{"ok", true}, {"eye_link", remap::to_json(*link)}});
    }
    if (p == "/api/remap/bypass") {
        if (r.method != "POST")
            return method_not_allowed();
        if (!body.is_object() || !body.contains("on") || !body["on"].is_boolean())
            return bad("expected {\"on\": bool}");
        rs.set_bypass(body["on"].get<bool>());
        return reply_json(c, r, 200, {{"ok", true}, {"bypass", rs.profile().bypass}});
    }
    if (p == "/api/remap/calibrate") {
        if (get)
            return reply_json(c, r, 200, calib_json(rs.calibration(), rs.calibrating()));
        if (r.method != "POST")
            return method_not_allowed();
        const std::string action = body.is_object() ? body.value("action", "") : "";
        if (action == "begin") {
            std::vector<std::string> targets;
            if (body.contains("targets"))
                targets = body["targets"].get<std::vector<std::string>>();
            rs.calibrate_begin(targets);
            return reply_json(c, r, 200, calib_json(rs.calibration(), rs.calibrating()));
        }
        if (action == "status")
            return reply_json(c, r, 200, calib_json(rs.calibration(), rs.calibrating()));
        if (action == "end" || action == "cancel") {
            const bool apply = action == "end" && body.value("apply", true);
            json j = calib_json(rs.calibrate_end(apply), rs.calibrating());
            j["applied"] = apply;
            j["profile"] = remap::to_json(rs.profile());
            return reply_json(c, r, 200, j);
        }
        return bad("action must be begin, end, cancel or status");
    }
    if (p == "/api/remap/profiles") {
        if (!deps.profiles)
            return unavailable(c, r, "the profile store");
        remap::ProfileStore &store = *deps.profiles;
        auto listing = [&] {
            return json{{"active", store.active()}, {"current", rs.profile().name}, {"profiles", store.list()}};
        };
        if (get)
            return reply_json(c, r, 200, listing());
        if (r.method != "POST")
            return method_not_allowed();
        const std::string action = body.is_object() ? body.value("action", "") : "";
        std::string name = body.is_object() ? body.value("name", "") : "";
        std::string err;
        if (action == "save") {
            remap::Profile prof = rs.profile();
            if (name.empty())
                name = prof.name;
            if (!remap::ProfileStore::valid_name(name))
                return bad("invalid profile name");
            prof.name = name;
            if (!store.save(prof, &err))
                return reply_json(c, r, 500, error_json(err.empty() ? "cannot save" : err));
            store.set_active(name);
            rs.set_profile(prof);
        } else if (action == "load" || action == "new") {
            if (!remap::ProfileStore::valid_name(name))
                return bad("invalid profile name");
            std::optional<remap::Profile> prof;
            if (action == "load") {
                prof = store.load(name, &err);
                if (!prof)
                    return reply_json(c, r, 404, error_json(err.empty() ? "no such profile" : err));
            } else {
                prof = remap::Profile{};
                prof->name = name;
                if (!store.save(*prof, &err))
                    return reply_json(c, r, 500, error_json(err.empty() ? "cannot save" : err));
            }
            rs.set_profile(*prof);
            store.set_active(name);
        } else if (action == "delete") {
            if (name == store.active() || name == rs.profile().name)
                return reply_json(c, r, 409, error_json("cannot delete the active profile; load another first"));
            if (!store.remove(name))
                return reply_json(c, r, 404, error_json("no such profile"));
        } else if (action == "duplicate") {
            const std::string as = body.value("as", "");
            if (!remap::ProfileStore::valid_name(as))
                return bad("invalid new profile name");
            std::optional<remap::Profile> prof;
            if (name.empty() || name == rs.profile().name)
                prof = rs.profile();
            else
                prof = store.load(name, &err);
            if (!prof)
                return reply_json(c, r, 404, error_json(err.empty() ? "no such profile" : err));
            prof->name = as;
            if (!store.save(*prof, &err))
                return reply_json(c, r, 500, error_json(err.empty() ? "cannot save" : err));
        } else {
            return bad("action must be save, load, new, delete or duplicate");
        }
        json j = listing();
        j["ok"] = true;
        return reply_json(c, r, 200, j);
    }
    return reply_json(c, r, 404, error_json("no such endpoint: " + p));
}

bool WebUi::Impl::api_osc(Conn &c, const Request &r, const json &body) {
    const std::string &p = r.path;
    const bool get = r.method == "GET" || r.method == "HEAD";
    auto bad = [&](const std::string &msg) { return reply_json(c, r, 400, error_json(msg)); };
    auto method_not_allowed = [&] { return reply_json(c, r, 405, error_json("method not allowed")); };

    if (p == "/api/osc/layouts") {
        if (!get)
            return method_not_allowed();
        // The passthrough layout lists the signals that exist now.
        std::vector<std::string> available;
        ExpressionState::Snapshot s;
        if (deps.mapped)
            deps.mapped->snapshot(s);
        else if (deps.raw)
            deps.raw->snapshot(s);
        for (const auto &n : s.names)
            if (!n.empty() && n[0] != '_')
                available.push_back(n);
        json list = json::array();
        for (const auto &l : oscr::layouts()) {
            json m = json::object();
            for (oscr::Group g : {oscr::Group::All, oscr::Group::Face, oscr::Group::Eye}) {
                json arr = json::array();
                for (const auto &mp : oscr::layout_mappings(l.id, g, available))
                    arr.push_back(oscr::to_json(mp));
                m[oscr::to_string(g)] = std::move(arr);
            }
            list.push_back({{"id", l.id},
                            {"label", l.label},
                            {"description", l.description},
                            {"default_prefix", l.default_prefix},
                            {"default_port", l.default_port},
                            {"mappings", std::move(m)}});
        }
        return reply_json(c, r, 200, {{"layouts", list}, {"signals", available}});
    }
    if (p == "/api/osc/routes") {
        if (!deps.router)
            return unavailable(c, r, "the OSC router");
        if (get) {
            json routes = json::array(), status = json::array();
            for (const auto &rt : deps.router->routes())
                routes.push_back(oscr::to_json(rt));
            for (const auto &s : deps.router->status())
                status.push_back({{"id", s.id},
                                  {"active", s.active},
                                  {"dest", s.dest},
                                  {"error", s.error},
                                  {"sent", s.sent},
                                  {"errors", s.errors},
                                  {"msgs_per_s", std::round(s.msgs_per_s * 10) / 10},
                                  {"unresolved", s.unresolved}});
            return reply_json(c, r, 200, {{"routes", routes}, {"status", status}, {"schema", oscr::route_schema()}});
        }
        if (r.method != "PUT")
            return method_not_allowed();
        const json &arr = body.is_object() && body.contains("routes") ? body["routes"] : body;
        if (!arr.is_array())
            return bad("expected an array of routes");
        std::vector<oscr::Route> routes;
        for (const auto &j : arr) {
            std::string err;
            auto rt = oscr::route_from_json(j, &err);
            if (!rt)
                return bad("route " + j.value("id", std::string("?")) + ": " + (err.empty() ? "invalid" : err));
            routes.push_back(*rt);
        }
        std::string err;
        if (!deps.router->set_routes(routes, &err))
            return bad(err.empty() ? "the router refused the routes" : err);
        return reply_json(c, r, 200, {{"ok", true}});
    }
    if (p == "/api/osc/monitor") {
        if (!deps.monitor)
            return unavailable(c, r, "the OSC monitor");
        oscr::Monitor &m = *deps.monitor;
        if (get) {
            const uint64_t now = mono_ns();
            json sent = json::array(), received = json::array(), recent = json::array();
            for (const auto &e : m.sent())
                sent.push_back(entry_json(e, now));
            for (const auto &e : m.received())
                received.push_back(entry_json(e, now));
            for (const auto &msg : m.recent(size_t(int_param(r, "recent", 200, 0, 2000))))
                recent.push_back({{"ago_ms", msg.t_ns && now > msg.t_ns ? (now - msg.t_ns) / 1'000'000 : 0},
                                  {"incoming", msg.incoming},
                                  {"sender", msg.sender},
                                  {"dest", msg.dest},
                                  {"address", msg.address},
                                  {"value", msg.value}});
            return reply_json(c, r, 200,
                              {{"sent", sent}, {"received", received}, {"recent", recent},
                               {"listening", m.listening()}});
        }
        if (r.method != "POST")
            return method_not_allowed();
        const std::string action = body.is_object() ? body.value("action", "") : "";
        if (action == "clear") {
            m.clear();
        } else if (action == "listen" || action == "unlisten") {
            const int port = body.value("port", 0);
            if (port < 1 || port > 65535)
                return bad("port must be 1..65535");
            if (action == "listen") {
                std::string err;
                if (!m.listen(port, &err))
                    return reply_json(c, r, 409, error_json(err.empty() ? "cannot listen" : err));
            } else {
                m.unlisten(port);
            }
        } else {
            return bad("action must be clear, listen or unlisten");
        }
        return reply_json(c, r, 200, {{"ok", true}, {"listening", m.listening()}});
    }
    if (p == "/api/osc/test") {
        if (r.method != "POST")
            return method_not_allowed();
        if (!body.is_object())
            return bad("expected {\"host\", \"port\", \"address\", \"value\"}");
        std::string host = body.value("host", "127.0.0.1");
        if (host == "localhost")
            host = "127.0.0.1";
        const int port = body.value("port", 0);
        const std::string address = body.value("address", "");
        const std::string type = body.value("type", "float");
        float value = 0;
        if (body.contains("value") && body["value"].is_boolean())
            value = body["value"].get<bool>() ? 1.f : 0.f;
        else if (body.contains("value") && body["value"].is_number())
            value = body["value"].get<float>();
        sockaddr_in to{};
        to.sin_family = AF_INET;
        to.sin_port = htons(uint16_t(port));
        if (port < 1 || port > 65535)
            return bad("port must be 1..65535");
        if (inet_pton(AF_INET, host.c_str(), &to.sin_addr) != 1)
            return bad("host must be an IPv4 address");
        if (address.empty() || address[0] != '/' || address.size() > 512 ||
            address.find_first_of(" #*,?[]{}") != std::string::npos)
            return bad("address must start with '/' and have no spaces or OSC pattern characters");
        const auto msg = osc_message(address, type, value);
        const int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        const bool ok = fd >= 0 && sendto(fd, msg.data(), msg.size(), 0, reinterpret_cast<sockaddr *>(&to),
                                           sizeof(to)) == ssize_t(msg.size());
        const std::string why = ok ? "" : strerror(errno);
        if (fd >= 0)
            close(fd);
        if (!ok)
            return reply_json(c, r, 500, error_json("send failed: " + why));
        const std::string dest = host + ":" + std::to_string(port);
        if (deps.monitor)
            deps.monitor->record("web-test", dest, address, value, "test");
        return reply_json(c, r, 200, {{"ok", true}, {"dest", dest}, {"bytes", msg.size()}});
    }
    return reply_json(c, r, 404, error_json("no such endpoint: " + p));
}

bool WebUi::Impl::api_camera(Conn &c, const Request &r) {
    if (r.method != "GET" && r.method != "HEAD")
        return reply_json(c, r, 405, error_json("method not allowed"));
    if (!deps.preview)
        return unavailable(c, r, "the camera preview");
    if (r.path == "/api/camera")
        return reply_json(c, r, 200, {{"views", deps.preview->views()}, {"fps", deps.preview->fps()}});
    const std::string file = r.path.substr(12);
    const size_t dot = file.rfind('.');
    const std::string view = file.substr(0, dot), ext = dot == std::string::npos ? "" : file.substr(dot + 1);
    if (view.empty() || view.find('/') != std::string::npos)
        return reply_json(c, r, 404, error_json("no such view"));
    if (ext == "jpg" || ext == "jpeg") {
        std::vector<uint8_t> jpg;
        if (!deps.preview->jpeg(view, &jpg))
            return reply_json(c, r, 404, error_json("no frame for view " + view));
        return reply(c, r, 200, "image/jpeg", std::string_view(reinterpret_cast<const char *>(jpg.data()), jpg.size()),
                     {{"Cache-Control", "no-store"}});
    }
    if (ext == "mjpg" || ext == "mjpeg") {
        const auto views = deps.preview->views();
        if (std::find(views.begin(), views.end(), view) == views.end())
            return reply_json(c, r, 404, error_json("no frame for view " + view));
        return stream_mjpeg(c, r, view);
    }
    return reply_json(c, r, 404, error_json("use <view>.jpg or <view>.mjpg"));
}

bool WebUi::Impl::stream_events(Conn &c, const Request &r) {
    const int hz = int_param(r, "hz", 30, 1, 60);
    const std::string head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n"
                             "Connection: close\r\nX-Accel-Buffering: no\r\n\r\nretry: 2000\n\n";
    if (!send_str(c.fd, head, stopping))
        return false;
    const uint64_t period = 1'000'000'000ull / uint64_t(hz);
    uint64_t next = mono_ns(), last_send = 0;
    uint64_t last_seq = ~0ull;
    std::vector<std::string> names, sent_names;
    bool first = true;
    while (!stopping) {
        json j = values_json(&names);
        const uint64_t seq = j.value("seq", uint64_t(0));
        const uint64_t now = mono_ns();
        if (seq != last_seq || first) {
            if (first || names != sent_names) {
                j["names"] = names;
                sent_names = names;
            }
            first = false;
            last_seq = seq;
            const std::string ev = "data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
            if (!send_str(c.fd, ev, stopping))
                return false;
            last_send = now;
        } else if (now - last_send > 5'000'000'000ull) {
            if (!send_str(c.fd, ": keepalive\n\n", stopping))
                return false;
            last_send = now;
        }
        next = std::max(next + period, mono_ns());
        if (!sleep_until(next, stopping))
            break;
    }
    return false;
}

bool WebUi::Impl::stream_mjpeg(Conn &c, const Request &r, const std::string &view) {
    const int fps = int_param(r, "fps", deps.preview->fps(), 1, 60);
    const std::string head = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=babbleframe\r\n"
                             "Cache-Control: no-store\r\nConnection: close\r\n\r\n";
    if (!send_str(c.fd, head, stopping))
        return false;
    const uint64_t period = 1'000'000'000ull / uint64_t(fps);
    uint64_t next = mono_ns(), last_seq = 0;
    std::vector<uint8_t> jpg;
    while (!stopping) {
        uint64_t seq = 0;
        if (deps.preview->jpeg(view, &jpg, &seq) && seq != last_seq) {
            last_seq = seq;
            const std::string part = "--babbleframe\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     std::to_string(jpg.size()) + "\r\n\r\n";
            if (!send_str(c.fd, part, stopping) || !send_all(c.fd, jpg.data(), jpg.size(), stopping) ||
                !send_str(c.fd, "\r\n", stopping))
                return false;
        }
        next = std::max(next + period, mono_ns());
        if (!sleep_until(next, stopping))
            break;
    }
    return false;
}

WebUi::WebUi(WebOptions opt, WebDeps deps, ThreadSpec spec) : impl_(std::make_unique<Impl>()) {
    impl_->opt = std::move(opt);
    impl_->deps = std::move(deps);
    impl_->spec = std::move(spec);
}

WebUi::~WebUi() { stop(); }

bool WebUi::start(std::string *error) {
    Impl &m = *impl_;
    if (m.listen_fd >= 0)
        return true;
    auto fail = [&](const std::string &msg) {
        LOG.warn("%s", msg.c_str());
        if (error)
            *error = msg;
        if (m.listen_fd >= 0)
            close(m.listen_fd);
        m.listen_fd = -1;
        return false;
    };
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(m.opt.port));
    if (inet_pton(AF_INET, m.opt.bind.c_str(), &addr.sin_addr) != 1)
        return fail("web: bad bind address " + m.opt.bind);
    m.listen_fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (m.listen_fd < 0)
        return fail(std::string("web: socket: ") + strerror(errno));
    int one = 1;
    setsockopt(m.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(m.listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || listen(m.listen_fd, 16) != 0)
        return fail("web: cannot listen on " + m.opt.bind + ":" + std::to_string(m.opt.port) + ": " +
                    strerror(errno));
    socklen_t len = sizeof(addr);
    getsockname(m.listen_fd, reinterpret_cast<sockaddr *>(&addr), &len);
    m.bound_port = ntohs(addr.sin_port);
    m.start_ns = mono_ns();
    m.stopping = false;
    m.acceptor = start_thread(m.spec, [&m] { m.accept_loop(); });
    LOG.info("tuning UI on http://%s:%d/%s", m.opt.bind.c_str(), m.bound_port,
             m.opt.static_dir.empty() ? "" : (" (static files from " + m.opt.static_dir + ")").c_str());
    return true;
}

void WebUi::stop() {
    Impl &m = *impl_;
    if (m.listen_fd < 0)
        return;
    m.stopping = true;
    if (m.acceptor.joinable())
        m.acceptor.join();
    close(m.listen_fd);
    m.listen_fd = -1;
    std::list<std::unique_ptr<Impl::Conn>> conns;
    {
        // Wake the connection threads that wait in poll() or send().
        std::lock_guard lock(m.conns_mutex);
        for (auto &c : m.conns)
            if (c->fd >= 0)
                shutdown(c->fd, SHUT_RDWR);
        conns.swap(m.conns);
    }
    for (auto &c : conns)
        if (c->thread.joinable())
            c->thread.join();
    LOG.info("tuning UI stopped");
}

int WebUi::port() const { return impl_->bound_port; }

}
