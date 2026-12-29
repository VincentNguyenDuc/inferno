
#include "ops.hpp"
#include <algorithm>

namespace inferno::ops {

    float dot(const std::vector<float>& a, const std::vector<float>& b) {
        size_t s = a.size();
        float ans = 0;
        for (size_t i = 0; i < s; ++i)
            ans += a[i] * b[i];

        return ans;
    }

    float relu(float x) { return std::max(0.0f, x); }

    float identity(float x) { return x; }

} // namespace inferno::ops
