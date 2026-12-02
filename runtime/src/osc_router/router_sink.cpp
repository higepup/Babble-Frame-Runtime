#include "osc_router/osc_router_internal.h"

#include "core/clock.h"
#include "core/log.h"
#include "core/metrics.h"
#include "core/threading.h"
#include "state/expression_state.h"

#include <cerrno>
#include <cstring>
#include <set>
#include <unordered_map>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
const babble::log::Logger LOG("oscrouter");
}

namespace babble::oscr {

namespace {

constexpr size_t kMaxDatagram = 1400;   // Less than a 1500-byte MTU, so the network does not fragment it.
constexpr uint64_t kIdleWaitNs = 100'000'000;   // The longest wait, so keepalives and rate limits run on time.

// One mapping, compiled against the current signal list.
struct Out {
    std::string address, source;
    Expr expr;              // With each Signal node's index set.
    Mapping m;
    bool resolved = true;   // False if the expression reads a signal that does not exist.
    bool has_last = false;
    Wire last;
};

// One route while the sink runs. Only the sink thread touches the send state; status uses the atomics and `mu`.
struct RouteRt {
    Route r;
    int fd = -1;
    sockaddr_in to{};
    std::string dest;

    std::vector<Out> outs;
    size_t names_seen = SIZE_MAX;   // The signal count that `outs` was built for.
    uint64_t last_seq = 0;
    uint64_t last_send_ns = 0;
    uint64_t last_keepalive_ns = 0;
    std::vector<uint8_t> pending;
    size_t pending_values = 0;

    std::atomic<uint64_t> sent{0}, errors{0};
    std::atomic<double> rate{0};
    uint64_t rate_window_ns = 0, rate_window_sent = 0;
    uint64_t last_error_log_ns = 0;

    mutable std::mutex mu;   // Guards error and unresolved.
    std::string error;
    std::vector<std::string> unresolved;

    ~RouteRt() {
        if (fd >= 0)
            close(fd);
    }
};

struct Built {
    std::vector<std::unique_ptr<RouteRt>> routes;
};

}

struct RouterSink::Impl {
    std::string name;
    ThreadSpec spec;
    const ExpressionState &state;
    StatsRegistry &stats;
    std::vector<int> listen_ports;

    mutable std::mutex mu;
    std::shared_ptr<Built> built = std::make_shared<Built>();
    std::vector<Route> routes;

    std::thread thread;
    std::atomic<bool> stop{true};
    RateStat messages;
    Counter send_errors;

    Impl(const nlohmann::json &cfg, SinkDeps &deps)
        : name(deps.name), spec(thread_spec(deps.threads, cfg.value("thread", "osc"), "bbl-oscr")), state(deps.state),
          stats(deps.stats) {}

    void run();
    void rebuild(RouteRt &rt, const ExpressionState::Snapshot &snap);
    void send_route(RouteRt &rt, const ExpressionState::Snapshot &snap, bool keepalive);
    void add(RouteRt &rt, const Out &o, const Wire &w);
    void flush(RouteRt &rt);
    void datagram(RouteRt &rt, const uint8_t *buf, size_t n, size_t values);
};

RouterSink::RouterSink(const nlohmann::json &cfg, SinkDeps deps) : impl_(std::make_unique<Impl>(cfg, deps)) {
    std::vector<Route> routes;
    if (cfg.contains("routes") && cfg["routes"].is_array()) {
        for (const auto &j : cfg["routes"]) {
            std::string e;
            auto r = route_from_json(j, &e);
            if (r)
                routes.push_back(std::move(*r));
            else
                LOG.error("%s: skipping a route: %s", impl_->name.c_str(), e.c_str());
        }
    } else {
        routes = default_routes();
    }
    if (cfg.contains("listen") && cfg["listen"].is_array())
        for (const auto &p : cfg["listen"])
            if (p.is_number_integer())
                impl_->listen_ports.push_back(p.get<int>());
    std::string e;
    if (!set_routes(routes, &e))
        LOG.error("%s: %s", impl_->name.c_str(), e.c_str());
    impl_->stats.add(impl_->name + ".msgs_per_s", &impl_->messages);
    impl_->stats.add(impl_->name + ".send_errors", &impl_->send_errors);
}

RouterSink::~RouterSink() {
    stop();
    impl_->stats.remove_prefix(impl_->name + ".");
}

bool RouterSink::start() {
    if (!impl_->stop)
        return true;
    for (int p : impl_->listen_ports) {
        std::string e;
        if (!monitor().listen(p, &e))
            LOG.warn("%s: %s", impl_->name.c_str(), e.c_str());
    }
    impl_->stop = false;
    impl_->thread = start_thread(impl_->spec, [this] { impl_->run(); });
    LOG.info("%s: OSC router with %zu routes", impl_->name.c_str(), routes().size());
    return true;
}

void RouterSink::stop() {
    impl_->stop = true;
    if (impl_->thread.joinable())
        impl_->thread.join();
    for (int p : impl_->listen_ports)
        monitor().unlisten(p);
}

bool RouterSink::set_option(const std::string &key, const nlohmann::json &value) {
    if (key != "routes")
        return false;
    if (!value.is_array()) {
        LOG.warn("%s: routes must be an array", impl_->name.c_str());
        return false;
    }
    std::vector<Route> routes;
    for (const auto &j : value) {
        std::string e;
        auto r = route_from_json(j, &e);
        if (!r) {
            LOG.warn("%s: %s", impl_->name.c_str(), e.c_str());
            return false;
        }
        routes.push_back(std::move(*r));
    }
    std::string e;
    if (!set_routes(routes, &e)) {
        LOG.warn("%s: %s", impl_->name.c_str(), e.c_str());
        return false;
    }
    return true;
}

std::vector<Route> RouterSink::routes() const {
    std::lock_guard lock(impl_->mu);
    return impl_->routes;
}

bool RouterSink::set_routes(const std::vector<Route> &routes, std::string *error) {
    std::set<std::string> ids;
    for (const auto &r : routes) {
        if (!validate(r, error))
            return false;
        if (!ids.insert(r.id).second) {
            if (error)
                *error = "route id '" + r.id + "' is used twice";
            return false;
        }
    }
    auto b = std::make_shared<Built>();
    for (const auto &r : routes) {
        auto rt = std::make_unique<RouteRt>();
        rt->r = r;
        rt->to.sin_family = AF_INET;
        rt->to.sin_port = htons(uint16_t(r.port));
        inet_pton(AF_INET, r.host == "localhost" ? "127.0.0.1" : r.host.c_str(), &rt->to.sin_addr);
        rt->dest = (r.host == "localhost" ? std::string("127.0.0.1") : r.host) + ":" + std::to_string(r.port);
        if (r.enabled) {
            rt->fd = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
            if (rt->fd < 0) {
                rt->error = std::string("socket failed: ") + strerror(errno);
            } else {
                const int on = 1;   // Allow a broadcast address as the host.
                setsockopt(rt->fd, SOL_SOCKET, SO_BROADCAST, &on, sizeof(on));
            }
        }
        b->routes.push_back(std::move(rt));
    }
    std::lock_guard lock(impl_->mu);
    impl_->built = std::move(b);
    impl_->routes = routes;
    return true;
}

std::vector<RouterSink::RouteStatus> RouterSink::status() const {
    std::shared_ptr<Built> b;
    {
        std::lock_guard lock(impl_->mu);
        b = impl_->built;
    }
    std::vector<RouteStatus> out;
    for (const auto &rt : b->routes) {
        RouteStatus s;
        s.id = rt->r.id;
        s.active = rt->r.enabled && rt->fd >= 0;
        s.dest = rt->dest;
        s.sent = rt->sent.load();
        s.errors = rt->errors.load();
        s.msgs_per_s = rt->rate.load();
        {
            std::lock_guard lock(rt->mu);
            s.error = rt->error;
            s.unresolved = rt->unresolved;
        }
        out.push_back(std::move(s));
    }
    return out;
}

void RouterSink::Impl::rebuild(RouteRt &rt, const ExpressionState::Snapshot &snap) {
    std::unordered_map<std::string_view, int> index;
    for (size_t i = 0; i < snap.names.size(); i++)
        index.emplace(snap.names[i], int(i));
    std::vector<std::string> available;
    for (const auto &n : snap.names)
        if (!n.starts_with('_'))
            available.push_back(n);

    std::vector<std::string> unresolved;
    rt.outs.clear();
    for (auto &m : route_mappings(rt.r, available)) {
        auto e = parse_expr(m.expr);
        if (!e)
            continue;   // validate() checked every expression, so this does not happen.
        Out o;
        o.address = m.address;
        o.expr = *e;
        o.source = m.expr;
        for_each_signal(o.expr, [&](Expr &leaf) {
            auto it = index.find(leaf.name);
            leaf.index = it != index.end() ? it->second : -1;
            if (leaf.index < 0)
                o.resolved = false;
        });
        if (!o.resolved && std::find(unresolved.begin(), unresolved.end(), m.expr) == unresolved.end())
            unresolved.push_back(m.expr);
        o.m = std::move(m);
        rt.outs.push_back(std::move(o));
    }
    rt.names_seen = snap.names.size();
    std::lock_guard lock(rt.mu);
    rt.unresolved = std::move(unresolved);
}

void RouterSink::Impl::datagram(RouteRt &rt, const uint8_t *buf, size_t n, size_t values) {
    if (sendto(rt.fd, buf, n, MSG_DONTWAIT | MSG_NOSIGNAL, reinterpret_cast<const sockaddr *>(&rt.to),
               sizeof(rt.to)) == ssize_t(n)) {
        rt.sent.fetch_add(values, std::memory_order_relaxed);
        messages.tick(values);
        return;
    }
    // Drop the datagram if it fails, because the next update replaces it.
    rt.errors.fetch_add(1, std::memory_order_relaxed);
    send_errors.add();
    const uint64_t now = mono_ns();
    const std::string msg = strerror(errno);
    {
        std::lock_guard lock(rt.mu);
        rt.error = "send failed: " + msg;
    }
    if (now - rt.last_error_log_ns > 5'000'000'000ull) {
        LOG.warn("%s: route %s: send to %s failed: %s", name.c_str(), rt.r.id.c_str(), rt.dest.c_str(), msg.c_str());
        rt.last_error_log_ns = now;
    }
}

void RouterSink::Impl::flush(RouteRt &rt) {
    if (rt.pending_values)
        datagram(rt, rt.pending.data(), rt.pending.size(), rt.pending_values);
    rt.pending.clear();
    rt.pending_values = 0;
}

void RouterSink::Impl::add(RouteRt &rt, const Out &o, const Wire &w) {
    uint8_t buf[512];
    const size_t n = encode(o.address, w, buf, sizeof(buf));
    if (!n)
        return;
    monitor().record(rt.r.id, rt.dest, o.address, w.as_float(), o.source);
    if (!rt.r.bundle) {
        datagram(rt, buf, n, 1);
        return;
    }
    if (!rt.pending.empty() && rt.pending.size() + 4 + n > kMaxDatagram)
        flush(rt);
    if (rt.pending.empty()) {
        rt.pending.resize(16);
        memcpy(rt.pending.data(), "#bundle\0", 8);
        memset(rt.pending.data() + 8, 0, 8);
        rt.pending[15] = 1;   // Time tag 1 means "now".
    }
    const size_t at = rt.pending.size();
    rt.pending.resize(at + 4 + n);
    const uint32_t be = __builtin_bswap32(uint32_t(n));
    memcpy(rt.pending.data() + at, &be, 4);
    memcpy(rt.pending.data() + at + 4, buf, n);
    rt.pending_values++;
}

void RouterSink::Impl::send_route(RouteRt &rt, const ExpressionState::Snapshot &snap, bool keepalive) {
    const bool resend = keepalive || !rt.r.only_changed;
    auto leaf = [&](const Expr &e) -> std::optional<float> {
        if (e.index < 0 || size_t(e.index) >= snap.signals.size())
            return std::nullopt;
        const Signal &s = snap.signals[size_t(e.index)];
        if (s.t_ns == 0)
            return std::nullopt;   // No value yet.
        return s.value;
    };
    for (auto &o : rt.outs) {
        if (!o.resolved)
            continue;
        const std::optional<float> v = eval_with(o.expr, leaf);
        if (!v)
            continue;
        const float x = *v * o.m.scale + o.m.offset;
        if (!std::isfinite(x))
            continue;
        const Wire w = to_wire(o.m, x);
        if (!resend && o.has_last && o.last == w)
            continue;
        o.last = w;
        o.has_last = true;
        add(rt, o, w);
    }
    flush(rt);
}

void RouterSink::Impl::run() {
    uint64_t seq = 0;
    ExpressionState::Snapshot snap;
    std::shared_ptr<Built> b;
    while (!stop) {
        seq = state.wait_update(seq, std::chrono::nanoseconds(kIdleWaitNs));
        if (stop)
            break;
        {
            std::lock_guard lock(mu);
            b = built;
        }
        if (b->routes.empty())
            continue;
        state.snapshot(snap);
        const uint64_t now = mono_ns();
        for (auto &rtp : b->routes) {
            RouteRt &rt = *rtp;
            if (!rt.r.enabled || rt.fd < 0)
                continue;
            if (rt.rate_window_ns == 0 || now - rt.rate_window_ns >= 1'000'000'000ull) {
                const uint64_t s = rt.sent.load();
                if (rt.rate_window_ns)
                    rt.rate = double(s - rt.rate_window_sent) * 1e9 / double(now - rt.rate_window_ns);
                rt.rate_window_ns = now;
                rt.rate_window_sent = s;
            }
            if (rt.names_seen != snap.names.size())
                rebuild(rt, snap);
            const bool keepalive =
                rt.r.keepalive_s > 0 && now - rt.last_keepalive_ns >= uint64_t(rt.r.keepalive_s * 1e9);
            if (snap.seq == rt.last_seq && !keepalive)
                continue;   // Nothing new.
            if (rt.r.max_rate_hz > 0 && rt.last_send_ns && now - rt.last_send_ns < uint64_t(1e9 / rt.r.max_rate_hz))
                continue;   // The values stay pending until the next allowed time.
            rt.last_seq = snap.seq;
            rt.last_send_ns = now;
            if (keepalive)
                rt.last_keepalive_ns = now;
            send_route(rt, snap, keepalive);
        }
    }
}

}
