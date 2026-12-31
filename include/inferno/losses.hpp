#pragma once

#include "linalg.hpp"
#include <functional>

namespace inferno::losses {
    struct Loss {
        std::function<float(const linalg::Vector&, const linalg::Vector&)> value;
        std::function<linalg::Vector(const linalg::Vector&, const linalg::Vector&)> gradient;
    };

    // MSE
    float mse_value(const linalg::Vector& predictions, const linalg::Vector& targets);
    linalg::Vector mse_gradient(const linalg::Vector& predictions, const linalg::Vector& targets);
    inline const Loss mse(mse_value, mse_gradient);

} // namespace inferno::losses