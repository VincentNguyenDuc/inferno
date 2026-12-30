#pragma once

#include <functional>

namespace inferno::activations {
    struct Activation {
        std::function<float(float)> value;
        std::function<float(float)> gradient;
    };

    float relu_value(float x);
    float relu_gradient(float x);
    inline const Activation relu(relu_value, relu_gradient);

    float identity_value(float x);
    float identity_gradient(float);
    inline const Activation identity(identity_value, identity_gradient);

} // namespace inferno::activations