#include "osc_router/osc_router_internal.h"

#include "core/clock.h"
#include "core/log.h"

#include <cerrno>
#include <cstring>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
const babble::log::Logger LOG("oscmon");
}

namespace babble::oscr {

namespace {

constexpr size_t kRecentMax = 1000;        // Lines that the recent log keeps.
constexpr int kRecentPerSecond = 50;       // The sampling limit of the recent log.
constexpr size_t kMaxReceived = 4096;      // Distinct incoming addresses that the monitor keeps.
constexpr double kRateTau = 1.0;           // Seconds of the rate average.

void update_rate(Monitor::Entry &e, uint64_t now) {
    if (e.last_ns && now > e.last_ns) {
        const double dt = double(now - e.last_ns) / 1e9;
        const double alpha = 1.0 - std::exp(-dt / kRateTau);
        e.rate_hz += alpha * (1.0 / dt - e.rate_hz);
    }
    e.last_ns = now;
    e.count++;
}

// A rate that falls when the sender stops.
double current_rate(const Monitor::Entry &e, uint64_t now) {
    if (!e.last_ns || now <= e.last_ns)
        return e.rate_hz;
    const double idle = double(now - e.last_ns) / 1e9;
    return idle > 1.0 / std::max(e.rate_hz, 1e-3) * 2 ? std::min(e.rate_hz, 1.0 / idle) : e.rate_hz;
}

uint32_t be32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

// Reads a padded OSC string at `pos` and advances; returns false if it runs past the end.
bool read_string(const uint8_t *d, size_t n, size_t &pos, std::string &out) {
    const void *z = pos < n ? memchr(d + pos, 0, n - pos) : nullptr;
    if (!z)
        return false;
    const size_t len = size_t(static_cast<const uint8_t *>(z) - (d + pos));
    out.assign(reinterpret_cast<const char *>(d + pos), len);
    pos += (len + 4) & ~size_t(3);
    return pos <= n;
}

bool decode_message(const uint8_t *d, size_t n, std::vector<Decoded> &out) {
    size_t pos = 0;
    Decoded m;
    if (!read_string(d, n, pos, m.address) || m.address.empty() || m.address[0] != '/')
        return false;
    std::string tags;
    if (pos < n && d[pos] == ',' && !read_string(d, n, pos, tags))
        return false;
    bool have_value = false;
    auto add = [&](const std::string &t, float v, bool numeric) {
        if (!m.text.empty())
            m.text += ' ';
        m.text += t;
        if (numeric && !have_value) {
            m.value = v;
            have_value = true;
        }
    };
    for (size_t i = 1; i < tags.size(); i++) {
        const char t = tags[i];
        auto need = [&](size_t k) { return pos + k <= n; };
        switch (t) {
        case 'f': {
            if (!need(4))
                return false;
            const uint32_t b = be32(d + pos);
            float f;
            memcpy(&f, &b, 4);
            add(format_value(f), f, true);
            pos += 4;
            break;
        }
        case 'i': {
            if (!need(4))
                return false;
            const int32_t v = int32_t(be32(d + pos));
            add(std::to_string(v), float(v), true);
            pos += 4;
            break;
        }
        case 'h': {
            if (!need(8))
                return false;
            const int64_t v = int64_t((uint64_t(be32(d + pos)) << 32) | be32(d + pos + 4));
            add(std::to_string(v), float(v), true);
            pos += 8;
            break;
        }
        case 'd': {
            if (!need(8))
                return false;
            const uint64_t b = (uint64_t(be32(d + pos)) << 32) | be32(d + pos + 4);
            double v;
            memcpy(&v, &b, 8);
            add(format_value(float(v)), float(v), true);
            pos += 8;
            break;
        }
        case 's':
        case 'S': {
            std::string s;
            if (!read_string(d, n, pos, s))
                return false;
            add("\"" + s + "\"", 0, false);
            break;
        }
        case 'b': {
            if (!need(4))
                return false;
            const size_t len = be32(d + pos);
            pos += 4;
            if (len > n - pos)
                return false;
            add("<blob " + std::to_string(len) + ">", 0, false);
            pos += (len + 3) & ~size_t(3);
            break;
        }
        case 'T':
            add("T", 1, true);
            break;
        case 'F':
            add("F", 0, true);
            break;
        case 'N':
            add("nil", 0, false);
            break;
        case 'I':
            add("inf", 0, false);
            break;
        case 'c':
        case 'r':
        case 'm':
            if (!need(4))
                return false;
            add(std::string(1, t) + ":" + std::to_string(be32(d + pos)), 0, false);
            pos += 4;
            break;
        case 't':
            if (!need(8))
                return false;
            add("<timetag>", 0, false);
            pos += 8;
            break;
        case '[':
        case ']':
            break;
        default:
            add("<?" + std::string(1, t) + ">", 0, false);
            i = tags.size();   // The size of an unknown type is not known, so stop.
            break;
        }
    }
    out.push_back(std::move(m));
    return true;
}

bool decode_any(const uint8_t *d, size_t n, std::vector<Decoded> &out, int depth) {
    if (n >= 8 && memcmp(d, "#bundle\0", 8) == 0) {
        if (depth > 4 || n < 16)
            return false;
        size_t pos = 16;
        while (pos + 4 <= n) {
            const size_t len = be32(d + pos);
            pos += 4;
            if (len > n - pos || !decode_any(d + pos, len, out, depth + 1))
                return false;
            pos += len;
        }
        return pos == n;
    }
    return decode_message(d, n, out);
}

std::string key_of(std::string_view a, std::string_view b, std::string_view c) {
    std::string k;
    k.reserve(a.size() + b.size() + c.size() + 2);
    k.append(a).append(1, '\n').append(b).append(1, '\n').append(c);
    return k;
}

}

bool decode(const uint8_t *data, size_t size, std::vector<Decoded> &out) { return decode_any(data, size, out, 0); }

struct Monitor::Listener {
    int port = 0;
    int fd = -1;
    std::atomic<bool> stop{false};
    std::thread thread;
    ~Listener() {
        stop = true;
        if (thread.joinable())
            thread.join();
        if (fd >= 0)
            close(fd);
    }
};

Monitor::Monitor() = default;

Monitor::~Monitor() {
    std::map<int, std::unique_ptr<Listener>> l;
    {
        std::lock_guard lock(mutex_);
        l.swap(listeners_);
    }
}

void Monitor::record(std::string_view sender, std::string_view dest, std::string_view address, float value,
                     std::string_view source) {
    thread_local std::string key;
    key.clear();
    key.append(sender).append(1, '\n').append(dest).append(1, '\n').append(address);
    const uint64_t now = mono_ns();
    std::lock_guard lock(mutex_);
    auto it = sent_.find(key);
    if (it == sent_.end()) {
        Entry e;
        e.sender = sender;
        e.dest = dest;
        e.address = address;
        it = sent_.emplace(key, std::move(e)).first;
    }
    Entry &e = it->second;
    if (e.source != source)
        e.source = source;
    e.last = value;
    update_rate(e, now);

    if (now - recent_window_ns_ >= 1000000000ull) {
        recent_window_ns_ = now;
        recent_in_window_ = 0;
    }
    if (recent_in_window_ >= kRecentPerSecond)
        return;
    recent_in_window_++;
    recent_.push_back(Message{now, false, std::string(sender), std::string(dest), std::string(address),
                              format_value(value)});
    if (recent_.size() > kRecentMax)
        recent_.pop_front();
}

void Monitor::record_in(int port, std::string_view from, std::string_view address, std::string_view value, float f) {
    const std::string dest = "0.0.0.0:" + std::to_string(port);
    const std::string key = key_of(from, dest, address);
    const uint64_t now = mono_ns();
    std::lock_guard lock(mutex_);
    auto it = received_.find(key);
    if (it == received_.end()) {
        if (received_.size() >= kMaxReceived)
            return;
        Entry e;
        e.sender = from;
        e.dest = dest;
        e.address = address;
        it = received_.emplace(key, std::move(e)).first;
    }
    Entry &e = it->second;
    e.last = f;
    e.source = value;   // For incoming messages: the arguments as text.
    update_rate(e, now);

    if (now - recent_window_ns_ >= 1000000000ull) {
        recent_window_ns_ = now;
        recent_in_window_ = 0;
    }
    if (recent_in_window_ >= kRecentPerSecond)
        return;
    recent_in_window_++;
    recent_.push_back(Message{now, true, std::string(from), dest, std::string(address), std::string(value)});
    if (recent_.size() > kRecentMax)
        recent_.pop_front();
}

std::vector<Monitor::Entry> Monitor::sent() const {
    const uint64_t now = mono_ns();
    std::lock_guard lock(mutex_);
    std::vector<Entry> out;
    out.reserve(sent_.size());
    for (const auto &[k, e] : sent_) {
        out.push_back(e);
        out.back().rate_hz = current_rate(e, now);
    }
    return out;
}

std::vector<Monitor::Entry> Monitor::received() const {
    const uint64_t now = mono_ns();
    std::lock_guard lock(mutex_);
    std::vector<Entry> out;
    out.reserve(received_.size());
    for (const auto &[k, e] : received_) {
        out.push_back(e);
        out.back().rate_hz = current_rate(e, now);
    }
    return out;
}

std::vector<Monitor::Message> Monitor::recent(size_t max) const {
    std::lock_guard lock(mutex_);
    const size_t n = std::min(max, recent_.size());
    return std::vector<Message>(recent_.end() - std::ptrdiff_t(n), recent_.end());
}

void Monitor::clear() {
    std::lock_guard lock(mutex_);
    sent_.clear();
    received_.clear();
    recent_.clear();
    recent_in_window_ = 0;
}

bool Monitor::listen(int port, std::string *error) {
    if (port < 1 || port > 65535) {
        if (error)
            *error = "port " + std::to_string(port) + " is not a UDP port";
        return false;
    }
    {
        std::lock_guard lock(mutex_);
        if (listeners_.count(port))
            return true;
    }
    const int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        if (error)
            *error = std::string("socket failed: ") + strerror(errno);
        return false;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(uint16_t(port));
    if (bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        if (error)
            *error = "cannot listen on UDP port " + std::to_string(port) + ": " + strerror(errno);
        close(fd);
        return false;
    }
    timeval tv{0, 200000};   // The thread checks its stop flag at this interval.
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    auto l = std::make_unique<Listener>();
    l->port = port;
    l->fd = fd;
    Listener *lp = l.get();
    l->thread = std::thread([this, lp] {
        std::vector<uint8_t> buf(65536);
        std::vector<Decoded> msgs;
        while (!lp->stop) {
            sockaddr_in from{};
            socklen_t len = sizeof(from);
            const ssize_t n = recvfrom(lp->fd, buf.data(), buf.size(), 0, reinterpret_cast<sockaddr *>(&from), &len);
            if (n <= 0)
                continue;
            char ip[INET_ADDRSTRLEN] = "?";
            inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
            const std::string sender = std::string(ip) + ":" + std::to_string(ntohs(from.sin_port));
            msgs.clear();
            decode(buf.data(), size_t(n), msgs);   // Keep what decoded before a malformed part.
            for (const auto &m : msgs)
                record_in(lp->port, sender, m.address, m.text, m.value);
        }
    });
    {
        std::lock_guard lock(mutex_);
        if (!listeners_.count(port)) {
            listeners_[port] = std::move(l);
            LOG.info("listening for OSC on UDP port %d", port);
            return true;
        }
    }
    return true;   // Another call started the same port; `l` stops here.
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
    // The listener stops and joins outside the lock, because its thread takes the lock to record.
}

std::vector<int> Monitor::listening() const {
    std::lock_guard lock(mutex_);
    std::vector<int> out;
    for (const auto &[p, l] : listeners_)
        out.push_back(p);
    return out;
}

Monitor &monitor() {
    static Monitor m;
    return m;
}

}
