#pragma once

#include <cstddef>
#include <string_view>

namespace babble::web {

// One embedded file of runtime/web/ (made by cmake/embed_web.cmake).
struct Asset {
    const char *path;            // Relative to runtime/web/, e.g. "index.html" or "js/app.js".
    const unsigned char *data;
    size_t size;
};

const Asset *find_asset(std::string_view path);   // Null if there is no such file.
const Asset *all_assets();                        // Terminated by an entry with a null path.

}
