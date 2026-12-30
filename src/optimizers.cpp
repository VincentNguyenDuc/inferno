#include <inferno/optimizers.hpp>

#include <cmath>

namespace inferno::optimizers {

    SGD::SGD(float learning_rate)
        : learning_rate(learning_rate) {}

    void SGD::step(const std::vector<Parameter>& parameters) {
        for (const auto& p : parameters)
            for (size_t i = 0; i < p.values.size(); ++i)
                p.values[i] -= learning_rate * p.gradients[i];
    }

    Momentum::Momentum(float learning_rate, float beta)
        : learning_rate(learning_rate)
        , beta(beta) {}

    void Momentum::step(const std::vector<Parameter>& parameters) {
        if (velocities.empty())
            for (const auto& p : parameters)
                velocities.emplace_back(p.values.size()); // starts at zeros

        for (size_t k = 0; k < parameters.size(); ++k) {
            const auto& p = parameters[k];
            auto& velocity = velocities[k];
            for (size_t i = 0; i < p.values.size(); ++i) {
                velocity[i] = beta * velocity[i] + p.gradients[i];
                p.values[i] -= learning_rate * velocity[i];
            }
        }
    }

    Adam::Adam(float learning_rate, float beta1, float beta2, float epsilon)
        : learning_rate(learning_rate)
        , beta1(beta1)
        , beta2(beta2)
        , epsilon(epsilon) {}

    void Adam::step(const std::vector<Parameter>& parameters) {
        if (m.empty())
            for (const auto& p : parameters) {
                m.emplace_back(p.values.size());
                v.emplace_back(p.values.size());
            }

        ++t;
        float m_correction = 1.0f - std::pow(beta1, t);
        float v_correction = 1.0f - std::pow(beta2, t);

        for (size_t k = 0; k < parameters.size(); ++k) {
            const auto& p = parameters[k];
            for (size_t i = 0; i < p.values.size(); ++i) {
                float g = p.gradients[i];
                m[k][i] = beta1 * m[k][i] + (1.0f - beta1) * g;
                v[k][i] = beta2 * v[k][i] + (1.0f - beta2) * g * g;
                float m_hat = m[k][i] / m_correction;
                float v_hat = v[k][i] / v_correction;
                p.values[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
            }
        }
    }

} // namespace inferno::optimizers