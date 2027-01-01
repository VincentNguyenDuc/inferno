#pragma once

#include <inferno/tensor.hpp>

#include <cassert>

namespace inferno::losses {

    // Mean squared error, over all entries.
    struct MSE {
        template <AnyTensor T>
        float value(const T& predictions, const T& targets) const {
            assert(predictions.shape() == targets.shape());
            const auto p = predictions.values();
            const auto y = targets.values();

            float sum = 0.0f;
            for (size_t i = 0; i < p.size(); ++i) {
                const float diff = p[i] - y[i];
                sum += diff * diff;
            }
            return sum / p.size();
        }

        template <AnyTensor T>
        T gradient(const T& predictions, const T& targets) const {
            assert(predictions.shape() == targets.shape());
            const auto p = predictions.values();
            const auto y = targets.values();

            T result(predictions.shape());
            for (size_t i = 0; i < p.size(); ++i)
                result.values()[i] = 2.0f * (p[i] - y[i]) / p.size();
            return result;
        }
    };

    inline constexpr MSE mse;

} // namespace inferno::losses
