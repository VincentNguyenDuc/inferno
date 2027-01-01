#include <inferno/linalg.hpp>

#include <cassert>

namespace inferno::linalg {

    float dot(std::span<const float> a, std::span<const float> b) {
        assert(a.size() == b.size());
        float sum = 0.0f;
        for (size_t i = 0; i < a.size(); ++i)
            sum += a[i] * b[i];
        return sum;
    }

} // namespace inferno::linalg
