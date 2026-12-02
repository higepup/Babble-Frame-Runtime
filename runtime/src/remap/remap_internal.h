#pragma once

// Helpers shared by the remap sources.

#include "remap/remap.h"

#include <string>

namespace babble::remap::detail {

// The smallest input span that calibration accepts as a range.
inline constexpr float kMinCalibrationSpan = 0.05f;

// Checks the value ranges of a ParamMap and returns false with *error for a bad one.
bool validate(const ParamMap &p, std::string *error);

inline bool is_internal(const std::string &name) { return !name.empty() && name[0] == '_'; }

}
