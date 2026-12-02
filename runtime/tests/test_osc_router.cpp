#include <doctest/doctest.h>

#include "core/clock.h"
#include "core/metrics.h"
#include "osc_router/osc_router.h"
#include "osc_router/osc_router_internal.h"
#include "sink/osc.h"
#include "sink/osc_sink.h"
#include "state/expression_state.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <set>
#include <thread>

using namespace babble;
using namespace babble::oscr;
using json = nlohmann::json;

namespace {

// A UDP receiver on an ephemeral loopback port.
struct Rx {
    int fd = -1;
    int port = 0;
    Rx() {
        fd = socket(AF_INET, SOCK_DGRAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        REQUIRE(bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
        socklen_t len = sizeof(addr);
        getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
        port = ntohs(addr.sin_port);
        timeval tv{0, 50000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    ~Rx() { close(fd); }
    // Receives datagrams for `ms` milliseconds, or until `min_count` datagrams arrived.
    std::vector<std::vector<uint8_t>> collect(int ms, size_t min_count = SIZE_MAX) {
        std::vector<std::vector<uint8_t>> out;
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (std::chrono::steady_clock::now() < end && out.size() < min_count) {
            uint8_t buf[2048];
            const ssize_t n = recv(fd, buf, sizeof(buf), 0);
            if (n > 0)
                out.emplace_back(buf, buf + n);
        }
        return out;
    }
};

std::vector<Decoded> decode_all(const std::vector<std::vector<uint8_t>> &dgrams) {
    std::vector<Decoded> out;
    for (const auto &d : dgrams)
        CHECK(decode(d.data(), d.size(), out));
    return out;
}

int free_udp_port() {
    Rx r;
    return r.port;   // The port is free again once `r` closes.
}

void set_values(ExpressionState &state, const std::vector<std::pair<std::string, float>> &values) {
    std::vector<std::pair<SignalId, Signal>> v;
    const uint64_t now = mono_ns();
    for (const auto &[n, x] : values)
        v.push_back({state.add_signal(n), Signal{x, 1.0f, now}});
    state.update(v);
}

Route make_route(std::string id, int port, std::string layout, Group g = Group::All) {
    Route r;
    r.id = std::move(id);
    r.port = port;
    r.layout = std::move(layout);
    r.group = g;
    r.keepalive_s = 0;
    return r;
}

Mapping map_of(std::string address, std::string expr, ValueType t = ValueType::Float) {
    Mapping m;
    m.address = std::move(address);
    m.expr = std::move(expr);
    m.type = t;
    return m;
}

}

TEST_CASE("osc router: signals are classified as eye or face") {
    CHECK(classify("LeftEyeLid") == Group::Eye);
    CHECK(classify("RightEyeX") == Group::Eye);
    CHECK(classify("LeftEyeBrow") == Group::Eye);
    CHECK(classify("PupilSize") == Group::Eye);
    CHECK(classify("GazeX") == Group::Eye);
    CHECK(classify("jawOpen") == Group::Face);
    CHECK(classify("mouthSmileLeft") == Group::Face);
    CHECK(classify("tongueOut") == Group::Face);
    CHECK(group_from_string("face") == Group::Face);
    CHECK(group_from_string("eye") == Group::Eye);
    CHECK(group_from_string("all") == Group::All);
    CHECK_FALSE(group_from_string("Face"));
    for (Group g : {Group::All, Group::Face, Group::Eye})
        CHECK(group_from_string(to_string(g)) == g);
    size_t eyes = 0;
    for (const auto &s : known_signals())
        eyes += classify(s) == Group::Eye;
    CHECK(eyes == 12);
    CHECK(known_signals().size() == 12 + 45);
}

TEST_CASE("osc router: expressions parse, evaluate and nest") {
    const std::map<std::string, float, std::less<>> v = {{"a", 0.25f}, {"b", 0.75f}, {"c", -0.5f}};
    auto ev = [&](const std::string &text) -> std::optional<float> {
        std::string err;
        auto e = parse_expr(text, &err);
        REQUIRE_MESSAGE(e, text << ": " << err);
        return eval(*e, v);
    };
    CHECK(*ev("a") == doctest::Approx(0.25));
    CHECK(*ev("  1 ") == doctest::Approx(1));
    CHECK(*ev("-0.5") == doctest::Approx(-0.5));
    CHECK(*ev("avg(a, b)") == doctest::Approx(0.5));
    CHECK(*ev("max(a, b, c)") == doctest::Approx(0.75));
    CHECK(*ev("min(a, b, c)") == doctest::Approx(-0.5));
    CHECK(*ev("sum(a,b,c)") == doctest::Approx(0.5));
    CHECK(*ev("sub(b, a)") == doctest::Approx(0.5));
    CHECK(*ev("mul(b, 2)") == doctest::Approx(1.5));
    CHECK(*ev("inv(a)") == doctest::Approx(0.75));
    CHECK(*ev("neg(a)") == doctest::Approx(-0.25));
    CHECK(*ev("abs(c)") == doctest::Approx(0.5));
    CHECK(*ev("clamp(mul(b, 4), 0, 1)") == doctest::Approx(1));
    CHECK(*ev("pos(c)") == doctest::Approx(0));
    CHECK(*ev("negpart(c)") == doctest::Approx(0.5));
    CHECK(*ev("sub(avg(a, b), mul(neg(c), inv(clamp(b, 0, 0.5))))") == doctest::Approx(0.25));
    CHECK(*ev("sum(mul(a, 0.75), mul(b, 0.25))") == doctest::Approx(0.375));
    // A missing signal gives no value.
    CHECK_FALSE(ev("avg(a, missing)"));

    auto e = parse_expr("sub(avg(a, b), a)");
    REQUIRE(e);
    CHECK(expr_signals(*e) == std::vector<std::string>{"a", "b"});
    CHECK(to_string(*e) == "sub(avg(a, b), a)");
    CHECK(to_string(*parse_expr("max( x ,-2.5 )")) == "max(x, -2.5)");
}

TEST_CASE("osc router: bad expressions are rejected with a message") {
    for (const char *bad : {"", "   ", "foo(a)", "sub(a)", "sub(a, b, c)", "clamp(a, 0)", "avg()", "avg(a,", "avg(a b)",
                            "a b", "(a)", "a)", "_internal", "avg(a, _raw)", "1e99", "inv(a, b)", "#"}) {
        std::string err;
        CHECK_MESSAGE(!parse_expr(bad, &err), bad);
        CHECK_MESSAGE(!err.empty(), bad);
    }
    std::string err;
    CHECK_FALSE(parse_expr("sub(a)", &err));
    CHECK(err.find("sub") != std::string::npos);
    CHECK_FALSE(parse_expr("nope(a)", &err));
    CHECK(err.find("nope") != std::string::npos);
    // Nesting is limited.
    std::string deep;
    for (int i = 0; i < 40; i++)
        deep += "neg(";
    deep += "a";
    for (int i = 0; i < 40; i++)
        deep += ")";
    CHECK_FALSE(parse_expr(deep, &err));
    // A signal named like a function is still a signal without parentheses.
    CHECK(parse_expr("avg"));
}

TEST_CASE("osc router: values go on the wire as float, bool, int and VRCFT binary bits") {
    CHECK(value_type_from_string("binary") == ValueType::Binary);
    for (ValueType t : {ValueType::Float, ValueType::Bool, ValueType::Int, ValueType::Binary})
        CHECK(value_type_from_string(to_string(t)) == t);
    CHECK_FALSE(value_type_from_string("double"));

    Mapping m;
    CHECK(to_wire(m, 0.5f).tag == 'f');
    m.type = ValueType::Bool;
    CHECK(to_wire(m, 0.5f).tag == 'T');
    CHECK(to_wire(m, 0.49f).tag == 'F');
    m.type = ValueType::Int;
    CHECK(to_wire(m, 2.6f).i == 3);
    CHECK(to_wire(m, -2.6f).i == -3);

    // 0.7 with 3 bits is int(5.6) = 5 = 0b101.
    m.type = ValueType::Binary;
    m.bits = 3;
    auto bits_of = [&](float v) {
        std::string s;
        for (int b = 0; b < 3; b++) {
            m.bit = b;
            s += to_wire(m, v).tag;
        }
        m.bit = -1;
        s += to_wire(m, v).tag;
        return s;
    };
    CHECK(bits_of(0.7f) == "TFTF");
    CHECK(bits_of(-0.7f) == "TFTT");
    CHECK(bits_of(1.0f) == "TTTF");
    CHECK(bits_of(0.0f) == "FFFF");

    uint8_t buf[64];
    size_t n = encode("/a", Wire{'T', 0, 0}, buf, sizeof(buf));
    REQUIRE(n == 8);
    CHECK(memcmp(buf, "/a\0\0,T\0\0", 8) == 0);
    n = encode("/abc", Wire{'i', 0, 258}, buf, sizeof(buf));
    REQUIRE(n == 16);
    CHECK(memcmp(buf + 8, ",i\0\0\0\0\x01\x02", 8) == 0);
    // A float message is the same as the existing encoder.
    uint8_t ref[64];
    const size_t rn = osc::encode_float("/jawOpen", 0.25f, ref, sizeof(ref));
    n = encode("/jawOpen", Wire{'f', 0.25f, 0}, buf, sizeof(buf));
    CHECK(n == rn);
    CHECK(memcmp(buf, ref, n) == 0);
    CHECK(encode("/too-long", Wire{}, buf, 8) == 0);
}

TEST_CASE("osc router: OSC addresses are validated") {
    CHECK(valid_osc_address("/avatar/parameters/FT/v2/JawOpen"));
    CHECK(valid_osc_address("/jawOpen"));
    CHECK_FALSE(valid_osc_address(""));
    CHECK_FALSE(valid_osc_address("/"));
    CHECK_FALSE(valid_osc_address("jawOpen"));
    CHECK_FALSE(valid_osc_address("/a b"));
    CHECK_FALSE(valid_osc_address("/a/"));
    CHECK_FALSE(valid_osc_address("/a//b"));
    CHECK_FALSE(valid_osc_address("/a*"));
    CHECK_FALSE(valid_osc_address("/{prefix}/a"));
    CHECK_FALSE(valid_osc_address("/a#"));
}

TEST_CASE("osc router: mappings and routes round-trip through JSON") {
    Mapping m = map_of("{prefix}/v2/JawX", "sub(jawRight, jawLeft)");
    m.scale = 2;
    m.offset = -0.5f;
    auto back = mapping_from_json(to_json(m));
    REQUIRE(back);
    CHECK(*back == m);
    Mapping b = map_of("/x/JawOpen4", "jawOpen", ValueType::Binary);
    b.bit = 2;
    b.bits = 3;
    CHECK(to_json(b)["bit"] == 2);
    REQUIRE(mapping_from_json(to_json(b)));
    CHECK(*mapping_from_json(to_json(b)) == b);

    std::string err;
    CHECK_FALSE(mapping_from_json(json{{"address", "/a"}}, &err));
    CHECK_FALSE(mapping_from_json(json{{"address", "nope"}, {"expr", "a"}}, &err));
    CHECK_FALSE(mapping_from_json(json{{"address", "/a"}, {"expr", "sub(a)"}}, &err));
    CHECK(err.find("sub") != std::string::npos);
    CHECK_FALSE(mapping_from_json(json{{"address", "/a"}, {"expr", "a"}, {"type", "double"}}, &err));
    CHECK_FALSE(mapping_from_json(json{{"address", "/a"}, {"expr", "a"}, {"scale", "2"}}, &err));
    CHECK_FALSE(mapping_from_json(json{{"address", "/a"}, {"expr", "a"}, {"type", "binary"}, {"bit", 5}, {"bits", 3}},
                                  &err));
    CHECK_FALSE(mapping_from_json(json::array(), &err));

    Route r = make_route("face_pc", 9123, "custom", Group::Face);
    r.label = "Face to PC";
    r.host = "192.168.1.20";
    r.custom = {m, b};
    r.prefix = "/avatar/parameters/FT";
    r.bundle = true;
    r.max_rate_hz = 60;
    r.only_changed = false;
    r.keepalive_s = 2.5;
    r.binary_bits = 3;
    r.enabled = false;
    auto rb = route_from_json(to_json(r), &err);
    REQUIRE_MESSAGE(rb, err);
    CHECK(*rb == r);

    // Missing keys keep the defaults.
    auto d = route_from_json(json{{"id", "x"}});
    REQUIRE(d);
    Route def;
    def.id = "x";
    CHECK(*d == def);

    for (const json &bad : {json{{"id", "Bad Id"}}, json{{"id", ""}}, json{{"id", "x"}, {"port", 0}},
                            json{{"id", "x"}, {"port", 70000}}, json{{"id", "x"}, {"host", "pc.local"}},
                            json{{"id", "x"}, {"layout", "nope"}}, json{{"id", "x"}, {"group", "mouth"}},
                            json{{"id", "x"}, {"prefix", "no-slash"}}, json{{"id", "x"}, {"max_rate_hz", -1}},
                            json{{"id", "x"}, {"keepalive_s", "1"}}, json{{"id", "x"}, {"binary_bits", 9}},
                            json{{"id", "x"}, {"custom", json::array({json{{"address", "/a"}, {"expr", "avg("}}})}},
                            json{{"id", "x"}, {"enabled", 1}}}) {
        err.clear();
        CHECK_MESSAGE(!route_from_json(bad, &err), bad.dump());
        CHECK_MESSAGE(!err.empty(), bad.dump());
    }
}

TEST_CASE("osc router: the route schema covers every route and mapping field") {
    const json s = route_schema();
    REQUIRE(s.is_array());
    std::set<std::string> keys;
    for (const auto &e : s) {
        REQUIRE(e.contains("key"));
        CHECK(e.contains("label"));
        CHECK(e.contains("group"));
        CHECK(e.contains("kind"));
        keys.insert(e["key"].get<std::string>());
        if (e["kind"] == "choice") {
            REQUIRE(e.contains("options"));
            CHECK(e["options"].size() == e["labels"].size());
        }
    }
    const json route_json = to_json(Route{});   // Named: items() would dangle on a temporary.
    for (const auto &[k, v] : route_json.items())
        CHECK_MESSAGE(keys.count(k), k);
    CHECK(keys.size() == route_json.size());

    const json *layout = nullptr, *custom = nullptr;
    for (const auto &e : s) {
        if (e["key"] == "layout")
            layout = &e;
        if (e["key"] == "custom")
            custom = &e;
    }
    REQUIRE(layout);
    REQUIRE(custom);
    for (const auto &l : layouts()) {
        CHECK(std::find((*layout)["options"].begin(), (*layout)["options"].end(), l.id) != (*layout)["options"].end());
        CHECK((*layout)["defaults"][l.id]["port"] == l.default_port);
    }
    std::set<std::string> fields;
    for (const auto &f : (*custom)["fields"])
        fields.insert(f["key"].get<std::string>());
    Mapping bm = map_of("/a", "a", ValueType::Binary);
    const json bm_json = to_json(bm);
    for (const auto &[k, v] : bm_json.items())
        CHECK_MESSAGE(fields.count(k), k);
    CHECK((*custom)["functions"].size() == 12);
}

TEST_CASE("osc router: every layout sends valid addresses and reads only known signals") {
    const auto &known = known_signals();
    for (const auto &l : layouts()) {
        CHECK(l.default_port > 0);
        CHECK((l.default_prefix.empty() || valid_osc_address(l.default_prefix)));
        size_t counts[3] = {};
        for (Group g : {Group::All, Group::Face, Group::Eye}) {
            Route r = make_route("t", 9000, l.id, g);
            const auto maps = route_mappings(r, known);
            counts[int(g)] = maps.size();
            std::set<std::string> addresses;
            for (const auto &m : maps) {
                CHECK_MESSAGE(valid_osc_address(m.address), l.id << ": " << m.address);
                CHECK_MESSAGE(addresses.insert(m.address).second, l.id << " repeats " << m.address);
                std::string err;
                auto e = parse_expr(m.expr, &err);
                REQUIRE_MESSAGE(e, l.id << ": " << m.expr << ": " << err);
                for (const auto &s : expr_signals(*e)) {
                    CHECK_MESSAGE(std::find(known.begin(), known.end(), s) != known.end(), l.id << ": " << s);
                    if (g != Group::All)
                        CHECK_MESSAGE(classify(s) == g, l.id << " " << to_string(g) << ": " << m.address);
                }
            }
        }
        MESSAGE(l.id << ": all " << counts[0] << ", face " << counts[1] << ", eye " << counts[2]);
        CHECK(counts[0] > 0);
        CHECK(counts[0] == counts[1] + counts[2]);
    }
    CHECK(layout_mappings("nope", Group::All, known).empty());
    CHECK(layout_mappings("custom", Group::All, known).empty());
}

TEST_CASE("osc router: built-in layouts use the documented parameter names") {
    const auto &known = known_signals();
    auto find = [](const std::vector<Mapping> &maps, const std::string &a) -> const Mapping * {
        for (const auto &m : maps)
            if (m.address == a)
                return &m;
        return nullptr;
    };
    Route v2 = make_route("v", 9000, "vrcft_v2");
    auto maps = route_mappings(v2, known);
    for (const char *p : {"JawOpen", "EyeLidLeft", "EyeLeftX", "EyeY", "MouthClosed", "SmileFrownLeft", "JawX",
                          "MouthX", "CheekPuffSuckLeft", "TongueX", "PupilDilation", "LipFunnel"})
        CHECK_MESSAGE(find(maps, std::string("/avatar/parameters/FT/v2/") + p), p);
    CHECK(find(maps, "/avatar/parameters/FT/v2/SmileFrownLeft")->expr == "sub(mouthSmileLeft, mouthFrownLeft)");

    Route bin = make_route("b", 9000, "vrcft_v2_binary");
    bin.binary_bits = 3;
    maps = route_mappings(bin, known);
    const std::string base = "/avatar/parameters/FT/v2/";
    REQUIRE(find(maps, base + "JawOpen1"));
    CHECK(find(maps, base + "JawOpen4")->bit == 2);
    CHECK(find(maps, base + "JawOpen4")->type == ValueType::Binary);
    CHECK_FALSE(find(maps, base + "JawOpen8"));
    CHECK_FALSE(find(maps, base + "JawOpenNegative"));   // JawOpen is never negative.
    REQUIRE(find(maps, base + "JawXNegative"));
    CHECK(find(maps, base + "JawXNegative")->bit == -1);
    REQUIRE(find(maps, base + "EyeLeftX"));   // Gaze stays float.
    CHECK(find(maps, base + "EyeLeftX")->type == ValueType::Float);

    // Baballonia: the same addresses as the osc and babble_osc sinks (prefix "" + "/" + signal).
    maps = route_mappings(make_route("bb", 8888, "baballonia"), {"jawOpen", "LeftEyeX", "_LeftEyeLidRaw"});
    REQUIRE(maps.size() == 2);
    CHECK(maps[0].address == "/jawOpen");
    CHECK(maps[1].address == "/LeftEyeX");

    maps = route_mappings(make_route("e", 9000, "etvr"), known);
    for (const char *p : {"LeftEyeX", "RightEyeX", "EyesY", "LeftEyeLidExpandedSqueeze", "CombinedEyeLidExpandedSqueeze",
                          "EyesDilation", "LeftEyeLid"})
        CHECK_MESSAGE(find(maps, std::string("/avatar/parameters/") + p), p);
    CHECK(route_mappings(make_route("e", 9000, "etvr", Group::Face), known).empty());

    maps = route_mappings(make_route("r", 9010, "resonite"), known);
    CHECK(find(maps, "/babble/eye/LeftEyeLid"));
    CHECK(find(maps, "/babble/face/jawOpen"));

    // A custom prefix and an extra mapping that replaces a layout address.
    Route p = make_route("p", 9100, "passthrough", Group::Face);
    p.prefix = "/x";
    p.custom = {map_of("{prefix}/jawOpen", "mul(jawOpen, 2)"), map_of("/x/extra", "LeftEyeLid")};
    maps = route_mappings(p, {"jawOpen", "tongueOut", "LeftEyeLid"});
    REQUIRE(maps.size() == 2);   // The eye mapping does not belong to a face route.
    CHECK(maps[0].address == "/x/jawOpen");
    CHECK(maps[0].expr == "mul(jawOpen, 2)");
    CHECK(maps[1].address == "/x/tongueOut");
}

TEST_CASE("osc router: default routes are valid, unique and disabled") {
    auto routes = default_routes();
    std::set<std::string> ids, layout_ids;
    bool face = false, eye = false;
    for (const auto &r : routes) {
        std::string err;
        CHECK_MESSAGE(validate(r, &err), err);
        CHECK(ids.insert(r.id).second);
        CHECK_FALSE(r.enabled);
        layout_ids.insert(r.layout);
        face |= r.group == Group::Face;
        eye |= r.group == Group::Eye;
    }
    for (const auto &l : layouts())
        CHECK_MESSAGE(layout_ids.count(l.id), l.id);
    CHECK(face);
    CHECK(eye);
}

TEST_CASE("osc router: the monitor keeps sent values, a sampled recent log, and clears") {
    Monitor m;
    m.record("r1", "127.0.0.1:9000", "/a", 0.5f, "jawOpen");
    m.record("r1", "127.0.0.1:9000", "/a", 0.75f, "jawOpen");
    m.record("r2", "127.0.0.1:9001", "/a", 1.0f);
    auto sent = m.sent();
    REQUIRE(sent.size() == 2);
    const auto &e = sent[0].sender == "r1" ? sent[0] : sent[1];
    CHECK(e.count == 2);
    CHECK(e.last == doctest::Approx(0.75));
    CHECK(e.source == "jawOpen");
    CHECK(e.dest == "127.0.0.1:9000");
    CHECK(e.last_ns > 0);
    auto recent = m.recent();
    REQUIRE(recent.size() == 3);
    CHECK(recent.back().sender == "r2");
    CHECK(recent.back().value == "1");
    CHECK_FALSE(recent.back().incoming);
    CHECK(m.recent(1).size() == 1);

    for (int i = 0; i < 500; i++)
        m.record("flood", "127.0.0.1:1", "/f" + std::to_string(i % 10), float(i));
    CHECK(m.recent(1000).size() <= 50);   // At most 50 lines per second.
    CHECK(m.sent().size() == 12);
    CHECK(m.received().empty());
    m.clear();
    CHECK(m.sent().empty());
    CHECK(m.recent().empty());
}

TEST_CASE("osc router: the monitor listens and decodes incoming OSC") {
    Monitor m;
    const int port = free_udp_port();
    std::string err;
    REQUIRE_MESSAGE(m.listen(port, &err), err);
    CHECK(m.listen(port));   // Again is fine.
    CHECK(m.listening() == std::vector<int>{port});
    Monitor other;
    CHECK_FALSE(other.listen(port, &err));   // The port is taken.
    CHECK(err.find(std::to_string(port)) != std::string::npos);
    CHECK_FALSE(other.listen(0, &err));

    // A bundle with a float message, an int message, a T/F/string message, and a single message after it.
    std::vector<uint8_t> bundle(16);
    memcpy(bundle.data(), "#bundle\0", 8);
    bundle[15] = 1;
    auto element = [&](const std::vector<uint8_t> &msg) {
        uint8_t sz[4];
        osc::write_element_size(sz, msg.size());
        bundle.insert(bundle.end(), sz, sz + 4);
        bundle.insert(bundle.end(), msg.begin(), msg.end());
    };
    uint8_t buf[128];
    size_t n = osc::encode_float("/avatar/parameters/FT/v2/JawOpen", 0.5f, buf, sizeof(buf));
    element({buf, buf + n});
    n = encode("/avatar/change", Wire{'i', 0, 42}, buf, sizeof(buf));
    element({buf, buf + n});
    const uint8_t mixed[] = {'/', 'm', 'i', 'x', 0, 0, 0, 0, ',', 'T', 'F', 's', 0, 0, 0, 0, 'h', 'i', 0, 0};
    element({mixed, mixed + sizeof(mixed)});

    int tx = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(uint16_t(port));
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sendto(tx, bundle.data(), bundle.size(), 0, reinterpret_cast<sockaddr *>(&to), sizeof(to));
    n = encode("/single", Wire{'F', 0, 0}, buf, sizeof(buf));
    sendto(tx, buf, n, 0, reinterpret_cast<sockaddr *>(&to), sizeof(to));
    const uint8_t junk[] = {1, 2, 3};
    sendto(tx, junk, sizeof(junk), 0, reinterpret_cast<sockaddr *>(&to), sizeof(to));
    close(tx);

    std::vector<Monitor::Entry> got;
    for (int i = 0; i < 100 && got.size() < 4; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        got = m.received();
    }
    REQUIRE(got.size() == 4);
    std::map<std::string, Monitor::Entry> by;
    for (const auto &e : got)
        by[e.address] = e;
    CHECK(by["/avatar/parameters/FT/v2/JawOpen"].last == doctest::Approx(0.5));
    CHECK(by["/avatar/change"].last == doctest::Approx(42));
    CHECK(by["/avatar/change"].source == "42");
    CHECK(by["/mix"].source == "T F \"hi\"");
    CHECK(by["/mix"].last == doctest::Approx(1));
    CHECK(by["/single"].source == "F");
    CHECK(by["/single"].dest == "0.0.0.0:" + std::to_string(port));
    CHECK(by["/single"].sender.starts_with("127.0.0.1:"));
    auto recent = m.recent();
    REQUIRE_FALSE(recent.empty());
    CHECK(recent.back().incoming);
    CHECK(m.sent().empty());

    m.unlisten(port);
    CHECK(m.listening().empty());
    CHECK(other.listen(port, &err));   // The port is free again.
}

TEST_CASE("osc router: malformed datagrams do not decode") {
    std::vector<Decoded> out;
    const uint8_t no_nul[] = {'/', 'a', 'b', 'c'};
    CHECK_FALSE(decode(no_nul, sizeof(no_nul), out));
    const uint8_t short_float[] = {'/', 'a', 0, 0, ',', 'f', 0, 0, 0, 0};
    CHECK_FALSE(decode(short_float, sizeof(short_float), out));
    uint8_t bad_bundle[24] = {'#', 'b', 'u', 'n', 'd', 'l', 'e', 0};
    bad_bundle[19] = 200;   // An element larger than the datagram.
    CHECK_FALSE(decode(bad_bundle, sizeof(bad_bundle), out));
}

TEST_CASE("osc router: routes send face and eye to their own ports") {
    Rx face_rx, eye_rx;
    json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    RouterSink sink(json{{"routes", json::array()}}, SinkDeps{"router_split", threads, state, stats});
    Route face = make_route("split_face", face_rx.port, "resonite", Group::Face);
    Route eye = make_route("split_eye", eye_rx.port, "vrcft_v2", Group::Eye);
    eye.custom = {map_of("/test/missing", "avg(LeftEyeLid, NoSuchEyeSignal)")};
    std::string err;
    REQUIRE_MESSAGE(sink.set_routes({face, eye}, &err), err);
    REQUIRE(sink.start());
    set_values(state, {{"jawOpen", 0.5f}, {"LeftEyeLid", 1.0f}, {"LeftEyeWiden", 0.0f}, {"RightEyeLid", 0.5f},
                       {"RightEyeWiden", 0.0f}, {"_LeftEyeLidRaw", 0.3f}});

    auto f = decode_all(face_rx.collect(500, 1));
    auto e = decode_all(eye_rx.collect(500, 5));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto status = sink.status();
    sink.stop();

    REQUIRE(f.size() == 1);
    CHECK(f[0].address == "/babble/face/jawOpen");
    CHECK(f[0].value == doctest::Approx(0.5));
    std::map<std::string, float> ev;
    for (const auto &d : e)
        ev[d.address] = d.value;
    CHECK(ev.size() == 3);
    CHECK(ev["/avatar/parameters/FT/v2/EyeLidLeft"] == doctest::Approx(0.75));
    CHECK(ev["/avatar/parameters/FT/v2/EyeLidRight"] == doctest::Approx(0.375));
    CHECK(ev["/avatar/parameters/FT/v2/EyeLid"] == doctest::Approx(0.5625));

    REQUIRE(status.size() == 2);
    CHECK(status[0].id == "split_face");
    CHECK(status[0].active);
    CHECK(status[0].dest == "127.0.0.1:" + std::to_string(face_rx.port));
    CHECK(status[0].sent == 1);
    CHECK(status[1].sent == 3);
    // The gaze signals and the custom signal are not registered.
    const auto &un = status[1].unresolved;
    CHECK(std::find(un.begin(), un.end(), "avg(LeftEyeLid, NoSuchEyeSignal)") != un.end());
    CHECK(std::find(un.begin(), un.end(), "LeftEyeX") != un.end());
    CHECK(std::find(un.begin(), un.end(), "sum(mul(LeftEyeLid, 0.75), mul(LeftEyeWiden, 0.25))") == un.end());
    CHECK(status[0].unresolved.empty());

    // Every sent message is in the monitor with its source expression.
    bool found = false;
    for (const auto &m : monitor().sent())
        if (m.sender == "split_eye" && m.address == "/avatar/parameters/FT/v2/EyeLidLeft") {
            found = true;
            CHECK(m.source == "sum(mul(LeftEyeLid, 0.75), mul(LeftEyeWiden, 0.25))");
            CHECK(m.dest == "127.0.0.1:" + std::to_string(eye_rx.port));
            CHECK(m.last == doctest::Approx(0.75));
        }
    CHECK(found);
}

TEST_CASE("osc router: bundle mode packs one update into OSC bundles") {
    Rx rx;
    json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    RouterSink sink(json{{"routes", json::array()}}, SinkDeps{"router_bundle", threads, state, stats});
    Route r = make_route("bundle", rx.port, "vrcft_v2_binary", Group::Face);
    r.bundle = true;
    REQUIRE(sink.set_routes({r}));
    REQUIRE(sink.start());
    std::vector<std::pair<std::string, float>> values;
    for (const auto &s : known_signals())
        values.push_back({s, 0.5f});
    set_values(state, values);
    auto dgrams = rx.collect(300);
    sink.stop();
    REQUIRE(dgrams.size() >= 2);   // Hundreds of bits do not fit in one datagram.
    for (const auto &d : dgrams) {
        CHECK(d.size() <= 1400);
        REQUIRE(d.size() > 16);
        CHECK(memcmp(d.data(), "#bundle", 8) == 0);
    }
    auto msgs = decode_all(dgrams);
    CHECK(msgs.size() == route_mappings(r, known_signals()).size());
    std::map<std::string, std::string> v;
    for (const auto &m : msgs)
        v[m.address] = m.text;
    // 0.5 with 4 bits is 8 = 0b1000.
    CHECK(v["/avatar/parameters/FT/v2/JawOpen1"] == "F");
    CHECK(v["/avatar/parameters/FT/v2/JawOpen8"] == "T");
    CHECK(v["/avatar/parameters/FT/v2/JawXNegative"] == "F");
}

TEST_CASE("osc router: rate limit, only_changed and keepalive") {
    json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    RouterSink sink(json{{"routes", json::array()}}, SinkDeps{"router_rate", threads, state, stats});
    Rx limited_rx, changed_rx, keep_rx;
    Route limited = make_route("limited", limited_rx.port, "custom");
    limited.custom = {map_of("/v", "jawOpen")};
    limited.max_rate_hz = 10;
    limited.only_changed = false;
    Route changed = make_route("changed", changed_rx.port, "custom");
    changed.custom = {map_of("/v", "tongueOut")};
    Route keep = make_route("keep", keep_rx.port, "custom");
    keep.custom = {map_of("/v", "tongueOut")};
    keep.keepalive_s = 0.2;
    REQUIRE(sink.set_routes({limited, changed, keep}));
    REQUIRE(sink.start());

    // Updates at about 200 Hz for 0.6 s; tongueOut stays the same after the first update.
    std::thread writer([&] {
        for (int i = 0; i < 120; i++) {
            set_values(state, {{"jawOpen", float(i) / 120.0f}, {"tongueOut", 0.25f}});
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    std::vector<std::vector<uint8_t>> lim, chg, kept;
    std::thread r1([&] { lim = limited_rx.collect(1100); });
    std::thread r2([&] { chg = changed_rx.collect(1100); });
    kept = keep_rx.collect(1100);
    r1.join();
    r2.join();
    writer.join();
    sink.stop();

    MESSAGE("rate-limited datagrams: " << lim.size() << ", keepalive datagrams: " << kept.size());
    CHECK(lim.size() >= 4);
    CHECK(lim.size() <= 9);   // 10 Hz over about 0.7 s.
    CHECK(chg.size() == 1);   // Unchanged values are not sent again.
    CHECK(kept.size() >= 4);  // A resend every 0.2 s over 1.1 s.
    CHECK(kept.size() <= 7);
}

TEST_CASE("osc router: set_routes swaps routes, and a bad list changes nothing") {
    json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    Rx a, b;
    Route ra = make_route("swap", a.port, "custom");
    ra.custom = {map_of("/v", "jawOpen")};
    ra.only_changed = false;
    ra.keepalive_s = 0;   // No timed resends, so each update gives exactly one message.
    RouterSink sink(json{{"routes", json::array({to_json(ra)})}}, SinkDeps{"router_swap", threads, state, stats});
    REQUIRE(sink.routes().size() == 1);
    REQUIRE(sink.start());
    set_values(state, {{"jawOpen", 0.1f}});
    CHECK(a.collect(500, 1).size() == 1);

    std::string err;
    Route bad = ra;
    bad.host = "not-an-ip";
    CHECK_FALSE(sink.set_routes({ra, bad}, &err));
    CHECK(err.find("not-an-ip") != std::string::npos);
    Route dup = ra;
    CHECK_FALSE(sink.set_routes({ra, dup}, &err));
    CHECK(err.find("twice") != std::string::npos);
    CHECK_FALSE(sink.set_option("routes", json::array({json{{"id", "x"}, {"port", -1}}})));
    CHECK_FALSE(sink.set_option("unknown", json{}));
    CHECK(sink.routes() == std::vector<Route>{ra});
    set_values(state, {{"jawOpen", 0.2f}});
    CHECK(a.collect(500, 1).size() == 1);   // The old route still sends.

    Route rb = ra;
    rb.port = b.port;
    CHECK(sink.set_option("routes", json::array({to_json(rb)})));
    CHECK(sink.routes() == std::vector<Route>{rb});
    a.collect(100);   // Drop anything that was in flight.
    b.collect(200);   // A new route may send the current values (0.2) at once.
    set_values(state, {{"jawOpen", 0.3f}});
    auto got = decode_all(b.collect(500, 1));
    REQUIRE(got.size() == 1);
    CHECK(got[0].value == doctest::Approx(0.3));
    CHECK(a.collect(200).empty());

    // A disabled route opens no socket and sends nothing.
    rb.enabled = false;
    REQUIRE(sink.set_routes({rb}));
    set_values(state, {{"jawOpen", 0.4f}});
    CHECK(b.collect(300).empty());
    auto st = sink.status();
    REQUIRE(st.size() == 1);
    CHECK_FALSE(st[0].active);
    sink.stop();
}

TEST_CASE("osc router: a sink without routes in its config uses the default routes") {
    json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    RouterSink sink(json::object(), SinkDeps{"router_defaults", threads, state, stats});
    CHECK(sink.routes() == default_routes());
}

TEST_CASE("osc router: the osc sink records what it sends in the monitor") {
    Rx rx;
    json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    OscSink sink(json{{"port", rx.port}, {"prefix", "/hook"}}, SinkDeps{"osc_hook", threads, state, stats});
    REQUIRE(sink.start());
    set_values(state, {{"jawOpen", 0.625f}, {"_internal", 1.0f}});
    CHECK(rx.collect(500, 1).size() == 1);
    sink.stop();
    bool found = false;
    for (const auto &e : monitor().sent()) {
        if (e.sender != "osc_hook")
            continue;
        CHECK(e.address == "/hook/jawOpen");
        CHECK(e.dest == "127.0.0.1:" + std::to_string(rx.port));
        CHECK(e.source == "jawOpen");
        CHECK(e.last == doctest::Approx(0.625));
        found = true;
    }
    CHECK(found);
}
