#pragma once

#include <functional>
#include <vector>

namespace inferno::losses {
    struct Loss {
        std::function<float(const std::vector<float>&, const std::vector<float>&)> value;
        std::function<std::vector<float>(const std::vector<float>&, const std::vector<float>&)>
            gradient;
    };

    // MSE
    float mse_value(const std::vector<float>& predictions, const std::vector<float>& targets);
    std::vector<float> mse_gradient(
        const std::vector<float>& predictions, const std::vector<float>& targets
    );
    inline const Loss mse(mse_value, mse_gradient);

} // namespace inferno::losses