#pragma once

#include <vector>

namespace inferno::ops {

float dot(const std::vector<float>& a, const std::vector<float>& b);
float relu(float x);

} // namespace inferno::ops
