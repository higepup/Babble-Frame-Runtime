#include <doctest/doctest.h>

#include "core/clock.h"
#include "state/expression_state.h"
#include "web/http.h"
#include "web/web_ui.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

using namespace babble;
using namespace babble::web;
using json = nlohmann::json;

namespace {

int connect_to(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(uint16_t(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

void send_text(int fd, const std::string &s) {
    REQUIRE(::send(fd, s.data(), s.size(), MSG_NOSIGNAL) == ssize_t(s.size()));
}

// Reads until `done(buf)` is true, the peer closes, or the timeout passes.
template <typename F> std::string read_until(int fd, F done, int timeout_ms = 3000) {
    std::string buf;
    const uint64_t end = mono_ns() + uint64_t(timeout_ms) * 1'000'000ull;
    char chunk[8192];
    while (!done(buf) && mono_ns() < end) {
        pollfd p{fd, POLLIN, 0};
        if (poll(&p, 1, 50) <= 0)
            continue;
        const ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0)
            break;
        buf.append(chunk, size_t(n));
    }
    return buf;
}

struct Response {
    int status = 0;
    std::string head, body;
    std::string header(const std::string &name) const {
        std::string h = head;
        for (auto &c : h)
            c = char(std::tolower(static_cast<unsigned char>(c)));
        const auto p = h.find("\r\n" + name + ":");
        if (p == std::string::npos)
            return "";
        const auto s = p + 3 + name.size();
        std::string v = head.substr(s, head.find("\r\n", s) - s);
        v.erase(0, v.find_first_not_of(' '));
        return v;
    }
};

// Reads exactly one response that has a Content-Length.
Response read_response(int fd, std::string *rest = nullptr) {
    Response r;
    std::string buf = read_until(fd, [](const std::string &b) {
        const auto he = b.find("\r\n\r\n");
        if (he == std::string::npos)
            return false;
        const auto cl = b.find("Content-Length: ");
        if (cl == std::string::npos || cl > he)
            return true;
        return b.size() >= he + 4 + std::stoul(b.substr(cl + 16));
    });
    const auto he = buf.find("\r\n\r\n");
    REQUIRE(he != std::string::npos);
    r.head = buf.substr(0, he + 2);
    r.status = std::atoi(buf.c_str() + 9);
    const std::string cl = r.header("content-length");
    const size_t len = cl.empty() ? buf.size() - he - 4 : std::stoul(cl);
    REQUIRE(buf.size() >= he + 4 + len);
    r.body = buf.substr(he + 4, len);
    if (rest)
        *rest = buf.substr(he + 4 + len);
    return r;
}

Response request(int port, const std::string &method, const std::string &target, const std::string &body = "",
                 const std::string &extra_headers = "") {
    const int fd = connect_to(port);
    REQUIRE(fd >= 0);
    std::string req = method + " " + target + " HTTP/1.1\r\nHost: x\r\nConnection: close\r\n" + extra_headers;
    if (!body.empty())
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    send_text(fd, req + "\r\n" + body);
    Response r = read_response(fd);
    close(fd);
    return r;
}

WebOptions loopback() {
    WebOptions o;
    o.bind = "127.0.0.1";
    o.port = 0;
    return o;
}

ThreadSpec spec() { return ThreadSpec{"test-web", {}, 0}; }

}

TEST_CASE("http parse: a simple GET with a query") {
    http::Request r;
    size_t used = 0;
    const std::string s = "GET /api/stream?hz=30&x=a%20b+c&flag HTTP/1.1\r\nHost: h\r\nX-Babble-Token: t\r\n\r\n";
    REQUIRE(http::parse_request(s, &r, &used) == http::Parse::Ok);
    CHECK(used == s.size());
    CHECK(r.method == "GET");
    CHECK(r.path == "/api/stream");
    CHECK(r.param("hz") == "30");
    CHECK(r.param("x") == "a b c");
    CHECK(r.query.count("flag") == 1);
    CHECK(r.header("x-babble-token") == "t");
    CHECK(r.header("X-BABBLE-TOKEN") == "t");
    CHECK(r.keep_alive);
}

TEST_CASE("http parse: incomplete, pipelined, bodies and bare LF") {
    http::Request r;
    size_t used = 0;
    CHECK(http::parse_request("GET / HTTP/1.1\r\nHost: x\r\n", &r, &used) == http::Parse::Incomplete);
    CHECK(http::parse_request("", &r, &used) == http::Parse::Incomplete);
    CHECK(http::parse_request("POST /a HTTP/1.1\r\nContent-Length: 5\r\n\r\nab", &r, &used) ==
          http::Parse::Incomplete);

    const std::string two = "POST /a HTTP/1.1\r\nContent-Length: 3\r\n\r\nabcGET /b HTTP/1.1\r\n\r\n";
    REQUIRE(http::parse_request(two, &r, &used) == http::Parse::Ok);
    CHECK(r.body == "abc");
    CHECK(r.path == "/a");
    REQUIRE(http::parse_request(std::string_view(two).substr(used), &r, &used) == http::Parse::Ok);
    CHECK(r.path == "/b");
    CHECK(r.body.empty());

    REQUIRE(http::parse_request("GET /lf HTTP/1.0\nConnection: keep-alive\n\n", &r, &used) == http::Parse::Ok);
    CHECK(r.path == "/lf");
    CHECK(r.minor_version == 0);
    CHECK(r.keep_alive);
    REQUIRE(http::parse_request("GET / HTTP/1.0\r\n\r\n", &r, &used) == http::Parse::Ok);
    CHECK_FALSE(r.keep_alive);
    REQUIRE(http::parse_request("GET / HTTP/1.1\r\nConnection: Close\r\n\r\n", &r, &used) == http::Parse::Ok);
    CHECK_FALSE(r.keep_alive);
    // Leading empty lines are skipped.
    REQUIRE(http::parse_request("\r\nGET /x HTTP/1.1\r\n\r\n", &r, &used) == http::Parse::Ok);
    CHECK(r.path == "/x");
}

TEST_CASE("http parse: bad and too large requests") {
    http::Request r;
    size_t used = 0;
    std::string err;
    CHECK(http::parse_request("GET\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("GET / HTTP/2.0\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("GET noslash HTTP/1.1\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("GET / extra HTTP/1.1\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("G(T / HTTP/1.1\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("GET / HTTP/1.1\r\nNoColon\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("GET / HTTP/1.1\r\nBad Name: x\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", &r, &used) == http::Parse::Bad);
    CHECK(http::parse_request("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab", &r, &used) ==
          http::Parse::Bad);
    CHECK(http::parse_request("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", &r, &used, {}, &err) ==
          http::Parse::Bad);
    CHECK(err.find("transfer-encoding") != std::string::npos);
    CHECK(http::parse_request("GET /a%00b HTTP/1.1\r\n\r\n", &r, &used) == http::Parse::Bad);

    http::Limits lim;
    lim.max_header = 64;
    lim.max_body = 4;
    CHECK(http::parse_request("GET /" + std::string(100, 'a'), &r, &used, lim) == http::Parse::TooLarge);
    CHECK(http::parse_request("GET / HTTP/1.1\r\nX: " + std::string(100, 'a') + "\r\n\r\n", &r, &used, lim) ==
          http::Parse::TooLarge);
    CHECK(http::parse_request("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\n", &r, &used, lim) ==
          http::Parse::TooLarge);
}

TEST_CASE("http helpers: url decoding, safe paths and mime types") {
    CHECK(http::url_decode("a%2Fb%zz%4") == "a/b%zz%4");
    CHECK(http::url_decode("a+b") == "a+b");
    CHECK(http::url_decode("a+b", true) == "a b");
    const auto q = http::parse_query("a=1&a=2&b=&&c");
    CHECK(q.at("a") == "1");
    CHECK(q.at("b").empty());
    CHECK(q.count("c") == 1);

    CHECK(http::safe_relative_path("index.html"));
    CHECK(http::safe_relative_path("js/app.js"));
    CHECK_FALSE(http::safe_relative_path(""));
    CHECK_FALSE(http::safe_relative_path("../x"));
    CHECK_FALSE(http::safe_relative_path("a/../../x"));
    CHECK_FALSE(http::safe_relative_path("/etc/passwd"));
    CHECK_FALSE(http::safe_relative_path("a\\..\\b"));
    CHECK_FALSE(http::safe_relative_path(".hidden"));
    CHECK_FALSE(http::safe_relative_path("a//b"));
    CHECK_FALSE(http::safe_relative_path("a/"));
    CHECK_FALSE(http::safe_relative_path("c:x"));
    CHECK_FALSE(http::safe_relative_path(std::string("a\0b", 3)));

    CHECK(std::string(http::mime_type("x.JS")).find("javascript") != std::string::npos);
    CHECK(std::string(http::mime_type("a.css")).find("text/css") == 0);
    CHECK(std::string(http::mime_type("noext")) == "application/octet-stream");
    const std::string head = http::response_head(200, "text/plain", 5, false, {{"X-A", "b"}});
    CHECK(head.find("Content-Length: 5\r\n") != std::string::npos);
    CHECK(head.find("Connection: close\r\n") != std::string::npos);
    CHECK(head.find("X-A: b\r\n") != std::string::npos);
    CHECK(head.ends_with("\r\n\r\n"));
}

TEST_CASE("web options come from config[\"web\"]") {
    const auto o = web_options(json{{"web", {{"port", 9100}, {"token", "s"}, {"max_clients", 0}}}});
    CHECK(o.port == 9100);
    CHECK(o.token == "s");
    CHECK(o.max_clients == 1);
    CHECK(web_options(json::object()).port == 8099);
}

TEST_CASE("web server with null deps: routing, errors and static files") {
    WebUi ui(loopback(), WebDeps{}, spec());
    REQUIRE(ui.start());
    const int port = ui.port();
    REQUIRE(port > 0);

    auto info = request(port, "GET", "/api/info");
    CHECK(info.status == 200);
    CHECK(info.header("content-type") == "application/json");
    CHECK(std::stoul(info.header("content-length")) == info.body.size());
    const json j = json::parse(info.body);
    CHECK(j["features"]["remap"] == false);
    CHECK(j["features"]["camera"] == false);

    for (const char *path : {"/api/values", "/api/stream", "/api/remap", "/api/remap/profiles", "/api/osc/routes",
                             "/api/osc/monitor", "/api/camera", "/api/camera/eye_l.mjpg", "/api/stats", "/api/logs",
                             "/api/settings"}) {
        CAPTURE(path);
        const auto r = request(port, "GET", path);
        CHECK(r.status == 503);
        CHECK(json::parse(r.body).contains("error"));
    }
    CHECK(request(port, "GET", "/api/nope").status == 404);
    CHECK(request(port, "POST", "/api/info").status == 405);
    CHECK(request(port, "POST", "/api/settings", "{\"id\":\"x\",\"value\":1}").status == 503);
    CHECK(request(port, "PUT", "/api/remap/param", "{not json").status == 400);
    CHECK(request(port, "POST", "/api/osc/test", R"({"host":"127.0.0.1","port":0,"address":"/a"})").status == 400);
    CHECK(request(port, "POST", "/api/osc/test", R"({"host":"127.0.0.1","port":9,"address":"no"})").status == 400);
    CHECK(request(port, "POST", "/api/osc/test", R"({"host":"127.0.0.1","port":9,"address":"/a","value":1})")
              .status == 200);

    // The remap library parts work without a stage.
    const auto pv = request(port, "POST", "/api/remap/preview", R"({"param":{"target":"jawOpen"},"n":5})");
    REQUIRE(pv.status == 200);
    const json pj = json::parse(pv.body);
    REQUIRE(pj["points"].size() == 5);
    CHECK(pj["points"][0][0].get<double>() == doctest::Approx(0));
    CHECK(pj["points"][4][1].get<double>() == doctest::Approx(1));
    CHECK(request(port, "GET", "/api/remap/default?target=LeftEyeX").status == 200);
    CHECK(request(port, "GET", "/api/osc/layouts").status == 200);

    const auto index = request(port, "GET", "/");
    CHECK(index.status == 200);
    CHECK(index.header("content-type").find("text/html") == 0);
    CHECK(index.body.find("<html") != std::string::npos);
    CHECK(request(port, "GET", "/static/../web_ui.h").status == 404);
    CHECK(request(port, "GET", "/static/%2e%2e/CMakeLists.txt").status == 404);
    CHECK(request(port, "GET", "/static/nope.js").status == 404);
    CHECK(request(port, "GET", "/etc/passwd").status == 404);
    CHECK(request(port, "DELETE", "/").status == 405);

    // Keep-alive: two requests on one connection, and a pipelined pair.
    const int fd = connect_to(port);
    REQUIRE(fd >= 0);
    send_text(fd, "GET /api/info HTTP/1.1\r\n\r\n");
    std::string rest;
    CHECK(read_response(fd).status == 200);
    send_text(fd, "GET /api/nope HTTP/1.1\r\n\r\nGET /api/info HTTP/1.1\r\n\r\n");
    const auto first = read_response(fd, &rest);
    CHECK(first.status == 404);
    CHECK(first.header("connection") == "keep-alive");
    close(fd);

    // A bad request gets 400 and the connection closes.
    const int bad = connect_to(port);
    send_text(bad, "BROKEN\r\n\r\n");
    const std::string out = read_until(bad, [](const std::string &) { return false; }, 1000);
    CHECK(out.rfind("HTTP/1.1 400", 0) == 0);
    close(bad);
    ui.stop();
}

TEST_CASE("web server: token check") {
    WebOptions o = loopback();
    o.token = "s3cret";
    WebUi ui(o, WebDeps{}, spec());
    REQUIRE(ui.start());
    CHECK(request(ui.port(), "GET", "/api/info").status == 401);
    CHECK(request(ui.port(), "GET", "/api/info?token=wrong").status == 401);
    CHECK(request(ui.port(), "GET", "/api/info?token=s3cret").status == 200);
    CHECK(request(ui.port(), "GET", "/api/info", "", "X-Babble-Token: s3cret\r\n").status == 200);
    CHECK(request(ui.port(), "GET", "/").status == 200);   // Static files need no token.
}

TEST_CASE("web server: static_dir override with traversal protection") {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / ("babble_web_test_" + std::to_string(getpid()));
    fs::remove_all(base);
    fs::create_directories(base / "ui" / "js");
    std::ofstream(base / "ui" / "index.html") << "<html>from dir</html>";
    std::ofstream(base / "ui" / "js" / "a.js") << "let a = 1;";
    std::ofstream(base / "secret.txt") << "secret";
    fs::create_symlink(base / "secret.txt", base / "ui" / "link.txt");

    WebOptions o = loopback();
    o.static_dir = (base / "ui").string();
    WebUi ui(o, WebDeps{}, spec());
    REQUIRE(ui.start());
    const auto idx = request(ui.port(), "GET", "/");
    CHECK(idx.body == "<html>from dir</html>");
    const auto js = request(ui.port(), "GET", "/static/js/a.js");
    CHECK(js.status == 200);
    CHECK(js.header("content-type").find("javascript") != std::string::npos);
    CHECK(request(ui.port(), "GET", "/static/../secret.txt").status == 404);
    CHECK(request(ui.port(), "GET", "/static/js/%2E%2E/%2E%2E/secret.txt").status == 404);
    CHECK(request(ui.port(), "GET", "/static/link.txt").status == 404);   // A symlink out of the dir.
    ui.stop();
    fs::remove_all(base);
}

TEST_CASE("web server: SSE stream from a raw state, and stop() ends it") {
    ExpressionState raw;
    const SignalId a = raw.add_signal("jawOpen"), b = raw.add_signal("LeftEyeX");
    std::atomic<bool> run{true};
    std::thread feeder([&] {
        float v = 0;
        while (run) {
            const std::pair<SignalId, Signal> vals[] = {{a, {v, 1, mono_ns()}}, {b, {-v, 1, mono_ns()}}};
            raw.update(vals);
            v += 0.01f;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    WebDeps deps;
    deps.raw = &raw;
    WebUi ui(loopback(), deps, spec());
    REQUIRE(ui.start());

    const auto values = request(ui.port(), "GET", "/api/values");
    REQUIRE(values.status == 200);
    const json vj = json::parse(values.body);
    CHECK(vj["names"] == json({"jawOpen", "LeftEyeX"}));

    const int fd = connect_to(ui.port());
    send_text(fd, "GET /api/stream?hz=50 HTTP/1.1\r\n\r\n");
    auto count = [](const std::string &s) {
        size_t n = 0;
        for (size_t p = s.find("data: "); p != std::string::npos; p = s.find("data: ", p + 1))
            n++;
        return n;
    };
    const std::string s = read_until(fd, [&](const std::string &b) { return count(b) >= 3; });
    CHECK(s.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(s.find("Content-Type: text/event-stream") != std::string::npos);
    REQUIRE(count(s) >= 3);
    // The first event has the names, later ones do not.
    const size_t e1 = s.find("data: "), e2 = s.find("data: ", e1 + 1);
    const json first = json::parse(s.substr(e1 + 6, s.find("\n\n", e1) - e1 - 6));
    const json second = json::parse(s.substr(e2 + 6, s.find("\n\n", e2) - e2 - 6));
    CHECK(first["names"].size() == 2);
    CHECK(first["raw"].size() == 2);
    CHECK_FALSE(second.contains("names"));
    CHECK(second["seq"] != first["seq"]);

    const auto t0 = std::chrono::steady_clock::now();
    ui.stop();
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
    // The server closed the stream.
    (void)read_until(fd, [](const std::string &) { return false; }, 1000);
    char c;
    CHECK(recv(fd, &c, 1, MSG_DONTWAIT) == 0);
    close(fd);
    run = false;
    feeder.join();
}

TEST_CASE("PreviewTap crops eye frames and encodes JPEGs") {
    PreviewTap tap({{"fps", 60}, {"max_size", 400}});
    std::vector<uint8_t> px(512 * 512);
    for (size_t i = 0; i < px.size(); i++)
        px[i] = uint8_t(i * 7);
    auto frame = std::make_shared<Frame>();
    frame->origin = FrameOrigin::EyeL;
    frame->width = frame->height = frame->stride = 512;
    frame->data = px.data();
    StereoFrame sf;
    sf.left = frame;
    tap.offer_frames("eye", sf);
    REQUIRE(tap.views() == std::vector<std::string>{"eye_l"});

    std::vector<uint8_t> jpg;
    uint64_t seq1 = 0, seq2 = 0;
    REQUIRE(tap.jpeg("eye_l", &jpg, &seq1));
    REQUIRE(jpg.size() > 4);
    CHECK(jpg[0] == 0xFF);
    CHECK(jpg[1] == 0xD8);
    CHECK(jpg[jpg.size() - 2] == 0xFF);
    CHECK(jpg.back() == 0xD9);
    // The SOF0 marker gives the size: the 400x400 crop.
    size_t sof = 2;
    while (sof + 9 < jpg.size() && !(jpg[sof] == 0xFF && jpg[sof + 1] == 0xC0))
        sof++;
    REQUIRE(sof + 9 < jpg.size());
    CHECK(((jpg[sof + 5] << 8) | jpg[sof + 6]) == 400);
    CHECK(((jpg[sof + 7] << 8) | jpg[sof + 8]) == 400);
    CHECK_FALSE(tap.jpeg("face", &jpg));

    // A big mono frame is scaled down to fit max_size, and a new frame changes seq.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::vector<uint8_t> big(1000 * 800, 128);
    tap.offer_gray("eye_l", big.data(), 1000, 800, 1000);
    REQUIRE(tap.jpeg("eye_l", &jpg, &seq2));
    CHECK(seq2 != seq1);
    sof = 2;
    while (sof + 9 < jpg.size() && !(jpg[sof] == 0xFF && jpg[sof + 1] == 0xC0))
        sof++;
    REQUIRE(sof + 9 < jpg.size());
    CHECK(((jpg[sof + 7] << 8) | jpg[sof + 8]) <= 400);
}

TEST_CASE("web server: MJPEG stream framing") {
    PreviewTap tap({{"fps", 60}});
    std::vector<uint8_t> px(64 * 48, 100);
    tap.offer_gray("face", px.data(), 64, 48, 64);
    WebDeps deps;
    deps.preview = &tap;
    WebUi ui(loopback(), deps, spec());
    REQUIRE(ui.start());

    const auto list = request(ui.port(), "GET", "/api/camera");
    CHECK(json::parse(list.body)["views"] == json({"face"}));
    const auto still = request(ui.port(), "GET", "/api/camera/face.jpg");
    CHECK(still.status == 200);
    CHECK(still.header("content-type") == "image/jpeg");
    CHECK(request(ui.port(), "GET", "/api/camera/nope.jpg").status == 404);
    CHECK(request(ui.port(), "GET", "/api/camera/nope.mjpg").status == 404);

    std::atomic<bool> run{true};
    std::thread feeder([&] {
        uint8_t v = 0;
        while (run) {
            std::fill(px.begin(), px.end(), v++);
            tap.offer_gray("face", px.data(), 64, 48, 64);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    const int fd = connect_to(ui.port());
    send_text(fd, "GET /api/camera/face.mjpg?fps=30 HTTP/1.1\r\n\r\n");
    auto parts = [](const std::string &s) {
        size_t n = 0;
        for (size_t p = s.find("--babbleframe\r\n"); p != std::string::npos; p = s.find("--babbleframe\r\n", p + 1))
            n++;
        return n;
    };
    const std::string s = read_until(fd, [&](const std::string &b) { return parts(b) >= 3; });
    CHECK(s.find("multipart/x-mixed-replace; boundary=babbleframe") != std::string::npos);
    REQUIRE(parts(s) >= 3);
    // Check the first part: its headers, a JPEG of Content-Length bytes and CRLF before the next boundary.
    const size_t p1 = s.find("--babbleframe\r\n");
    const size_t ph = s.find("\r\n\r\n", p1);
    const size_t cl = s.find("Content-Length: ", p1);
    REQUIRE(cl < ph);
    const size_t len = std::stoul(s.substr(cl + 16));
    CHECK(uint8_t(s[ph + 4]) == 0xFF);
    CHECK(uint8_t(s[ph + 5]) == 0xD8);
    CHECK(s.substr(ph + 4 + len, 17) == "\r\n--babbleframe\r\n");

    const auto t0 = std::chrono::steady_clock::now();
    ui.stop();
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
    close(fd);
    run = false;
    feeder.join();
}

TEST_CASE("web server refuses clients over max_clients") {
    WebOptions o = loopback();
    o.max_clients = 1;
    WebUi ui(o, WebDeps{}, spec());
    REQUIRE(ui.start());
    const int held = connect_to(ui.port());
    send_text(held, "GET /api/info HTTP/1.1\r\n\r\n");   // Keep-alive, so it holds the slot.
    CHECK(read_response(held).status == 200);
    const auto r = request(ui.port(), "GET", "/api/info");
    CHECK(r.status == 503);
    close(held);
    ui.stop();
}
