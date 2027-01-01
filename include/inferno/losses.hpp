#pragma once

#include "linalg.hpp"
#include <functional>

namespace inferno::losses {
    struct Loss {
        std::function<float(const linalg::Vector&, const linalg::Vector&)> value;
        std::function<linalg::Vector(const linalg::Vector&, const linalg::Vector&)> gradient;
    };

    // MSE
    float mse_value(const linalg::Vector& predictions, const linalg::Vector& targets) {
        assert(predictions.size() == targets.size());

        float sum = 0.0f;
        for (size_t i = 0; i < predictions.size(); ++i) {
            float diff = predictions[i] - targets[i];
            sum += diff * diff;
        }
        return sum / predictions.size();
    }

    linalg::Vector mse_gradient(const linalg::Vector& predictions, const linalg::Vector& targets) {
        assert(predictions.size() == targets.size());

        linalg::Vector gradient(predictions.size());
        for (size_t i = 0; i < predictions.size(); ++i)
            gradient[i] = 2.0f * (predictions[i] - targets[i]) / predictions.size();
        return gradient;
    }
    inline const Loss mse(mse_value, mse_gradient);

} // namespace inferno::losses