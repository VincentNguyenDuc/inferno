#pragma once

#include <vector>

namespace inferno::ops {

    float dot(const std::vector<float>& a, const std::vector<float>& b);
    float relu(float x);
    float identity(float x);
    float mse(const std::vector<float>& inputs, const std::vector<float>& targets);

} // namespace inferno::ops
