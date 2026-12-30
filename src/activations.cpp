#include <inferno/activations.hpp>

#include <algorithm>

namespace inferno::activations {

    float relu_value(float x) { return std::max(0.0f, x); }
    float relu_gradient(float x) { return x > 0.0f ? 1.0f : 0.0f; }

    float identity_value(float x) { return x; }
    float identity_gradient(float) { return 1.0f; }

} // namespace inferno::activations
