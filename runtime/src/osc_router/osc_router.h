#pragma once

// Multi-route OSC output and an OSC monitor for debugging.
//
// A Route sends one group of signals (face, eye or all) to one host:port with one Layout. A Layout is a list of
// Mappings from an expression over the mapped signals to an OSC address. Built-in layouts:
//   "baballonia"  the Baballonia format that the VRCFT Babble module reads (the same as the existing babble_osc sink)
//   "vrcft_v2"    VRChat avatar parameters in the VRCFaceTracking v2 names (/avatar/parameters/FT/v2/...)
//   "vrcft_v2_binary"  the same parameters as binary-encoded bools (Name1, Name2, Name4, ..., NameNegative); the eye
//                 gaze stays float
//   "etvr"        EyeTrackVR / legacy eye parameters (/avatar/parameters/LeftEyeX, ...)
//   "resonite"    plain addresses for in-world OSC receivers or other apps (/babble/face/<name>, /babble/eye/<name>);
//                 the id is kept for saved routes. Resonite's own Babble driver reads the Babble OSC output instead.
//   "passthrough" every signal of the group as <prefix>/<signal name>
//   "custom"      the route's own mapping list
// Every message that any OSC output sends goes through the Monitor, so the debug view shows what is sent where.

#include "sink/sink.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace babble::oscr {

enum class Group { All, Face, Eye };
const char *to_string(Group g);
std::optional<Group> group_from_string(const std::string &s);
// Eye: names that contain "Eye" (LeftEyeLid, RightEyeX, ...) or start with "Pupil"/"Gaze". Face: everything else.
Group classify(std::string_view signal);
// The signal names that the runtime's pipelines produce (eye signals and the Baballonia face shapes).
const std::vector<std::string> &known_signals();

// An expression is one of:
//   "<signal>"            a signal value
//   "<number>"            a constant, e.g. "1" or "-0.5"
//   "avg(a, b, ...)"      "max(...)", "min(...)", "sum(...)"
//   "sub(a, b)"           a - b
//   "mul(a, b)"           a * b
//   "inv(a)"              1 - a
//   "neg(a)"              -a
//   "abs(a)"              |a|
//   "clamp(a, lo, hi)"
//   "pos(a)" / "negpart(a)"   max(a, 0) / max(-a, 0)
// Arguments are expressions, so they can nest.
struct Expr;
std::shared_ptr<const Expr> parse_expr(const std::string &text, std::string *error = nullptr);
// Returns nullopt if a signal that the expression reads has no value yet.
std::optional<float> eval(const Expr &e, const std::map<std::string, float, std::less<>> &values);
std::vector<std::string> expr_signals(const Expr &e);   // The signal names that the expression reads.
std::string to_string(const Expr &e);                    // The canonical text of an expression.

// Bool sends T/F with threshold 0.5. Int sends round(v). Binary sends one bool of VRCFaceTracking's binary parameter
// encoding: Mapping::bit 0..7 is bit `bit` of int(|v| * 2^bits) (all bits true for |v| ~ 1), and bit -1 is the
// "Negative" flag (v < 0).
enum class ValueType { Float, Bool, Int, Binary };
const char *to_string(ValueType t);
std::optional<ValueType> value_type_from_string(const std::string &s);

struct Mapping {
    std::string address;      // The OSC address, which can use "{prefix}".
    std::string expr;         // See parse_expr.
    float scale = 1, offset = 0;   // value * scale + offset after the expression.
    ValueType type = ValueType::Float;
    int bit = 0, bits = 4;    // Binary only: the bit index (-1 = the negative flag) and the number of bits (1..8).
    bool operator==(const Mapping &) const = default;
};
nlohmann::json to_json(const Mapping &m);
std::optional<Mapping> mapping_from_json(const nlohmann::json &j, std::string *error = nullptr);
// True for an OSC address that a receiver can match: '/' then printable ASCII without ' ', '#', '*', ',', '?', '[',
// ']', '{', '}', and no empty part. "{prefix}" must be replaced before this check.
bool valid_osc_address(std::string_view address);

struct LayoutInfo {
    std::string id, label, description;
    std::string default_prefix;
    int default_port = 0;
};
std::vector<LayoutInfo> layouts();   // The built-in layouts, without "custom".
// The mappings of a built-in layout for the signals in `available` (for passthrough), filtered by group.
// Returns an empty list for an unknown id.
std::vector<Mapping> layout_mappings(const std::string &id, Group group, const std::vector<std::string> &available);
// The same with the bit count for "vrcft_v2_binary" (1..8; the other overload uses 4).
std::vector<Mapping> layout_mappings(const std::string &id, Group group, const std::vector<std::string> &available,
                                     int binary_bits);
// The group of a mapping: Eye or Face if every signal that it reads is in that group, All if it reads both or none.
// A route of group Eye or Face sends the mappings of its group and the ones that read no signal.
Group mapping_group(const Mapping &m);

struct Route {
    std::string id;                // Unique, [a-z0-9_-]+.
    std::string label;
    bool enabled = true;
    std::string host = "127.0.0.1";
    int port = 9000;
    Group group = Group::All;
    std::string layout = "vrcft_v2";
    std::vector<Mapping> custom;   // Used when layout is "custom"; added to the layout's mappings otherwise ("extra").
    std::string prefix;            // Replaces "{prefix}" in addresses; "" uses the layout's default_prefix.
    bool bundle = false;           // Pack the messages of one update into OSC bundles.
    double max_rate_hz = 0;        // 0 = send on every update.
    bool only_changed = true;      // Skip values that did not change since the last send.
    double keepalive_s = 1.0;      // Send every value again at this interval even if unchanged (0 = off).
    int binary_bits = 4;           // The bits per parameter for "vrcft_v2_binary" (1..8); must match the avatar.
    bool operator==(const Route &) const = default;
};
// Returns false with *error if a field is invalid (id, host, port, layout, mappings, rates).
bool validate(const Route &r, std::string *error = nullptr);
// The prefix that a route uses: its own, or the layout's default.
std::string effective_prefix(const Route &r);
// The full mapping list of a route: the layout's mappings (or the custom list) and the extra custom mappings,
// filtered by the group, with "{prefix}" replaced. A later mapping replaces an earlier one with the same address.
std::vector<Mapping> route_mappings(const Route &r, const std::vector<std::string> &available);
// Describes every Route field for the UI, in the same format as remap::param_schema().
nlohmann::json route_schema();

nlohmann::json to_json(const Route &r);
std::optional<Route> route_from_json(const nlohmann::json &j, std::string *error = nullptr);
// The default routes: one disabled route per built-in layout with a separate face and eye example.
std::vector<Route> default_routes();

class Monitor {
public:
    struct Entry {
        std::string sender;          // The route id or sink name.
        std::string dest;            // "ip:port".
        std::string address;
        std::string source;          // The expression or signal that the value came from, "" if unknown.
        float last = 0;
        uint64_t count = 0;
        double rate_hz = 0;          // An exponential average of the send rate.
        uint64_t last_ns = 0;        // CLOCK_MONOTONIC.
    };
    struct Message {                 // One line of the recent-message log.
        uint64_t t_ns = 0;
        bool incoming = false;
        std::string sender, dest, address, value;
    };

    // Records one sent value. Thread safe and cheap enough for every message.
    void record(std::string_view sender, std::string_view dest, std::string_view address, float value,
                std::string_view source = {});
    std::vector<Entry> sent() const;
    std::vector<Entry> received() const;
    std::vector<Message> recent(size_t max = 200) const;   // Newest last. Logging is sampled at most 50 lines/s.
    void clear();

    // Listens for incoming OSC on a UDP port (e.g. 9001 for what VRChat sends), so the debug view can show which
    // parameters the receiver uses. Returns false with *error if the port cannot be bound.
    bool listen(int port, std::string *error = nullptr);
    void unlisten(int port);
    std::vector<int> listening() const;
    Monitor();
    ~Monitor();

private:
    struct Listener;
    void record_in(int port, std::string_view from, std::string_view address, std::string_view value, float f);
    mutable std::mutex mutex_;
    std::map<std::string, Entry, std::less<>> sent_;      // Key: sender + '\n' + dest + '\n' + address.
    std::map<std::string, Entry, std::less<>> received_;
    std::deque<Message> recent_;
    uint64_t recent_window_ns_ = 0;
    int recent_in_window_ = 0;
    std::map<int, std::unique_ptr<Listener>> listeners_;
};
Monitor &monitor();   // The process-wide monitor.

// Config type "osc_router": cfg["routes"] is an array of Route objects. It reads the mapped ExpressionState.
// Without "routes" it uses default_routes(). Other keys: "thread" (the thread key, default "osc") and "listen" (UDP
// ports that the monitor listens on while the sink runs, e.g. [9001]).
class RouterSink : public ISink {
public:
    RouterSink(const nlohmann::json &cfg, SinkDeps deps);
    ~RouterSink() override;
    bool start() override;
    void stop() override;
    bool set_option(const std::string &key, const nlohmann::json &value) override;   // "routes" replaces all routes.

    std::vector<Route> routes() const;
    // Replaces the routes; returns false with *error if a route is invalid (then nothing changes).
    bool set_routes(const std::vector<Route> &routes, std::string *error = nullptr);

    struct RouteStatus {
        std::string id;
        bool active = false;         // Enabled and the socket is open.
        std::string dest, error;
        uint64_t sent = 0, errors = 0;
        double msgs_per_s = 0;
        std::vector<std::string> unresolved;   // Mapping expressions that read signals that do not exist.
    };
    std::vector<RouteStatus> status() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
