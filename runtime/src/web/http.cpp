#include "web/http.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>

namespace babble::web::http {

namespace {

std::string lower(std::string_view s) {
    std::string out(s);
    for (char &c : out)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r'))
        s.remove_suffix(1);
    return s;
}

bool is_token_char(char c) {
    const auto u = static_cast<unsigned char>(c);
    return u > 32 && u < 127 && !std::strchr("()<>@,;:\\\"/[]?={}", c);
}

int hex_value(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

Parse fail(Parse p, std::string *error, const char *why) {
    if (error)
        *error = why;
    return p;
}

}

std::string Request::header(std::string_view name) const {
    const std::string key = lower(name);
    for (const auto &[k, v] : headers)
        if (k == key)
            return v;
    return {};
}

std::string Request::param(const std::string &name, const std::string &def) const {
    const auto it = query.find(name);
    return it == query.end() ? def : it->second;
}

Parse parse_request(std::string_view buf, Request *out, size_t *consumed, const Limits &limits, std::string *error) {
    // Browsers and tools send CRLF, but accept bare LF line ends too.
    size_t head_end = std::string_view::npos, body_start = 0;
    for (size_t i = 0; i < buf.size(); i++) {
        if (buf[i] != '\n')
            continue;
        if (i + 1 < buf.size() && buf[i + 1] == '\n') {
            head_end = i;
            body_start = i + 2;
            break;
        }
        if (i + 2 < buf.size() && buf[i + 1] == '\r' && buf[i + 2] == '\n') {
            head_end = i;
            body_start = i + 3;
            break;
        }
    }
    if (head_end == std::string_view::npos)
        return buf.size() > limits.max_header ? fail(Parse::TooLarge, error, "header too large") : Parse::Incomplete;
    if (head_end > limits.max_header)
        return fail(Parse::TooLarge, error, "header too large");

    Request r;
    std::string_view head = buf.substr(0, head_end);
    // Skip empty lines before the request line (RFC 9112 section 2.2).
    while (!head.empty() && (head.front() == '\r' || head.front() == '\n'))
        head.remove_prefix(1);
    size_t eol = head.find('\n');
    const std::string_view line = trim(head.substr(0, eol));
    head = eol == std::string_view::npos ? std::string_view{} : head.substr(eol + 1);

    const size_t sp1 = line.find(' ');
    const size_t sp2 = sp1 == std::string_view::npos ? sp1 : line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || line.find(' ', sp2 + 1) != line.npos)
        return fail(Parse::Bad, error, "bad request line");
    const std::string_view method = line.substr(0, sp1), target = line.substr(sp1 + 1, sp2 - sp1 - 1),
                           version = line.substr(sp2 + 1);
    if (method.empty() || !std::all_of(method.begin(), method.end(), is_token_char))
        return fail(Parse::Bad, error, "bad method");
    if (target.empty() || (target.front() != '/' && target != "*"))
        return fail(Parse::Bad, error, "bad target");
    if (version == "HTTP/1.1")
        r.minor_version = 1;
    else if (version == "HTTP/1.0")
        r.minor_version = 0;
    else
        return fail(Parse::Bad, error, "unsupported HTTP version");
    r.method = std::string(method);
    r.target = std::string(target);

    bool have_length = false;
    uint64_t length = 0;
    while (!head.empty()) {
        eol = head.find('\n');
        const std::string_view h = trim(head.substr(0, eol));
        head = eol == std::string_view::npos ? std::string_view{} : head.substr(eol + 1);
        if (h.empty())
            continue;
        const size_t colon = h.find(':');
        if (colon == std::string_view::npos || colon == 0)
            return fail(Parse::Bad, error, "bad header line");
        const std::string_view name = h.substr(0, colon);
        if (!std::all_of(name.begin(), name.end(), is_token_char))
            return fail(Parse::Bad, error, "bad header name");
        std::string key = lower(name);
        std::string value(trim(h.substr(colon + 1)));
        if (key == "content-length") {
            if (value.empty() || value.size() > 15 || !std::all_of(value.begin(), value.end(), ::isdigit))
                return fail(Parse::Bad, error, "bad content-length");
            const uint64_t n = std::stoull(value);
            if (have_length && n != length)
                return fail(Parse::Bad, error, "conflicting content-length");
            have_length = true;
            length = n;
        } else if (key == "transfer-encoding") {
            return fail(Parse::Bad, error, "transfer-encoding is not supported");
        }
        r.headers.emplace_back(std::move(key), std::move(value));
    }
    if (length > limits.max_body)
        return fail(Parse::TooLarge, error, "body too large");
    if (buf.size() - body_start < length)
        return Parse::Incomplete;
    r.body = std::string(buf.substr(body_start, size_t(length)));

    const std::string conn = lower(r.header("connection"));
    r.keep_alive = r.minor_version == 1 ? conn.find("close") == std::string::npos
                                        : conn.find("keep-alive") != std::string::npos;
    const size_t q = r.target.find('?');
    r.path = url_decode(std::string_view(r.target).substr(0, q));
    if (q != std::string::npos)
        r.query = parse_query(std::string_view(r.target).substr(q + 1));
    if (r.path.find('\0') != std::string::npos)
        return fail(Parse::Bad, error, "NUL in path");

    *out = std::move(r);
    *consumed = body_start + size_t(length);
    return Parse::Ok;
}

std::string url_decode(std::string_view s, bool plus_space) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '%' && i + 2 < s.size()) {
            const int hi = hex_value(s[i + 1]), lo = hex_value(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out += char(hi * 16 + lo);
                i += 2;
                continue;
            }
        }
        out += plus_space && s[i] == '+' ? ' ' : s[i];
    }
    return out;
}

std::map<std::string, std::string> parse_query(std::string_view q) {
    std::map<std::string, std::string> out;
    while (!q.empty()) {
        const size_t amp = q.find('&');
        const std::string_view part = q.substr(0, amp);
        q = amp == std::string_view::npos ? std::string_view{} : q.substr(amp + 1);
        if (part.empty())
            continue;
        const size_t eq = part.find('=');
        std::string key = url_decode(part.substr(0, eq), true);
        std::string value = eq == std::string_view::npos ? "" : url_decode(part.substr(eq + 1), true);
        out.emplace(std::move(key), std::move(value));   // The first value wins.
    }
    return out;
}

const char *status_text(int status) {
    switch (status) {
    case 200: return "OK";
    case 204: return "No Content";
    case 304: return "Not Modified";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default: return "Unknown";
    }
}

const char *mime_type(std::string_view path) {
    const size_t dot = path.rfind('.');
    const std::string ext = dot == std::string_view::npos ? "" : lower(path.substr(dot + 1));
    if (ext == "html" || ext == "htm")
        return "text/html; charset=utf-8";
    if (ext == "js" || ext == "mjs")
        return "text/javascript; charset=utf-8";
    if (ext == "css")
        return "text/css; charset=utf-8";
    if (ext == "json")
        return "application/json";
    if (ext == "svg")
        return "image/svg+xml";
    if (ext == "png")
        return "image/png";
    if (ext == "jpg" || ext == "jpeg")
        return "image/jpeg";
    if (ext == "ico")
        return "image/x-icon";
    if (ext == "txt")
        return "text/plain; charset=utf-8";
    if (ext == "woff2")
        return "font/woff2";
    return "application/octet-stream";
}

std::string response_head(int status, std::string_view content_type, size_t length, bool keep_alive,
                          const std::vector<std::pair<std::string, std::string>> &extra) {
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
    if (!content_type.empty())
        h += "Content-Type: " + std::string(content_type) + "\r\n";
    h += "Content-Length: " + std::to_string(length) + "\r\n";
    h += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    for (const auto &[k, v] : extra)
        h += k + ": " + v + "\r\n";
    h += "\r\n";
    return h;
}

bool safe_relative_path(std::string_view p) {
    if (p.empty() || p.front() == '/' || p.find('\\') != p.npos || p.find('\0') != p.npos || p.find(':') != p.npos)
        return false;
    while (!p.empty()) {
        const size_t slash = p.find('/');
        const std::string_view seg = p.substr(0, slash);
        if (seg.empty() || seg.front() == '.')
            return false;   // This rejects ".", ".." and hidden files.
        p = slash == std::string_view::npos ? std::string_view{} : p.substr(slash + 1);
        if (slash != std::string_view::npos && p.empty())
            return false;   // A trailing slash.
    }
    return true;
}

}
