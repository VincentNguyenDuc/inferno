
#include "ops.hpp"
#include <algorithm>
#include <cassert>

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

    float mse(const std::vector<float>& predictions, const std::vector<float>& targets) {
        assert(predictions.size() == targets.size());

        float sum = 0.0f;
        for (size_t i = 0; i < predictions.size(); ++i) {
            float diff = predictions[i] - targets[i];
            sum += diff * diff;
        }
        return sum / predictions.size();
    }

} // namespace inferno::ops
