#include <inferno/losses.hpp>

#include <cassert>

float inferno::losses::mse_value(
    const std::vector<float>& predictions, const std::vector<float>& targets
) {
    assert(predictions.size() == targets.size());

    float sum = 0.0f;
    for (size_t i = 0; i < predictions.size(); ++i) {
        float diff = predictions[i] - targets[i];
        sum += diff * diff;
    }
    return sum / predictions.size();
}

std::vector<float> inferno::losses::mse_gradient(
    const std::vector<float>& predictions, const std::vector<float>& targets
) {
    assert(predictions.size() == targets.size());

    std::vector<float> gradient(predictions.size());
    for (size_t i = 0; i < predictions.size(); ++i)
        gradient[i] = 2.0f * (predictions[i] - targets[i]) / predictions.size();
    return gradient;
}
