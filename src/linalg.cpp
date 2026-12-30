
#include <inferno/linalg.hpp>

#include <cassert>

namespace inferno::linalg {

    float dot(const std::vector<float>& a, const std::vector<float>& b) {
        assert(a.size() == b.size());
        size_t s = a.size();
        float ans = 0;
        for (size_t i = 0; i < s; ++i)
            ans += a[i] * b[i];

        return ans;
    }

} // namespace inferno::linalg
