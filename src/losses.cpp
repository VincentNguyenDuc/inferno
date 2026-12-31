#include <cassert>
#include <inferno/linalg.hpp>
#include <inferno/losses.hpp>

namespace inferno::losses {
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
} // namespace inferno::losses
