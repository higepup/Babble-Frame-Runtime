#pragma once

// The HTTP/1.1 pieces of the web UI server that do not touch sockets, so the tests can check them directly.

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace babble::web::http {

struct Request {
    std::string method;                 // "GET", "POST", ...
    std::string target;                 // The raw request target, e.g. "/api/stream?hz=30".
    std::string path;                   // The decoded path without the query, e.g. "/api/stream".
    std::map<std::string, std::string> query;
    std::vector<std::pair<std::string, std::string>> headers;   // Names in lower case.
    std::string body;
    int minor_version = 1;              // HTTP/1.<minor>.
    bool keep_alive = true;

    // The value of a header (case-insensitive name) or "" if it is missing.
    std::string header(std::string_view name) const;
    std::string param(const std::string &name, const std::string &def = "") const;
};

struct Limits {
    size_t max_header = 16 * 1024;      // The request line and the headers.
    size_t max_body = 1024 * 1024;
};

enum class Parse { Incomplete, Ok, Bad, TooLarge };

// Parses one request from the start of `buf`. On Ok, *consumed is the number of bytes that the request used, so a
// pipelined request can follow. Bad and TooLarge set *error to a short reason.
Parse parse_request(std::string_view buf, Request *out, size_t *consumed, const Limits &limits = {},
                    std::string *error = nullptr);

// Decodes %XX escapes (and '+' as a space when plus_space is set). Bad escapes are kept as they are.
std::string url_decode(std::string_view s, bool plus_space = false);
std::map<std::string, std::string> parse_query(std::string_view q);

const char *status_text(int status);
const char *mime_type(std::string_view path);

// The status line and the headers of a response, ending with the empty line.
std::string response_head(int status, std::string_view content_type, size_t length, bool keep_alive,
                          const std::vector<std::pair<std::string, std::string>> &extra = {});

// True if `p` is a relative path that cannot leave its base directory: no "..", no absolute path, no backslash, no
// NUL and no empty or hidden ('.'-prefixed) segment.
bool safe_relative_path(std::string_view p);

}
