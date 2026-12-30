#pragma once

#include <span>
#include <vector>

namespace inferno::optimizers {
    struct Parameter {
        std::span<float> values;
        std::span<const float> gradients;
    };

    class Optimizer {
    public:
        virtual ~Optimizer() = default;
        virtual void step(const std::vector<Parameter>& parameters) = 0;
    };

    class SGD : public Optimizer {
    public:
        explicit SGD(float learning_rate);
        void step(const std::vector<Parameter>& parameters) override;

    private:
        float learning_rate;
    };

    class Momentum : public Optimizer {
    public:
        explicit Momentum(float learning_rate, float beta = 0.9f);
        void step(const std::vector<Parameter>& parameters) override;

    private:
        float learning_rate;
        float beta;
        std::vector<std::vector<float>> velocities;
    };

    class Adam : public Optimizer {
    public:
        explicit Adam(
            float learning_rate, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f
        );
        void step(const std::vector<Parameter>& parameters) override;

    private:
        float learning_rate, beta1, beta2, epsilon;
        int t = 0;
        std::vector<std::vector<float>> m;
        std::vector<std::vector<float>> v;
    };

} // namespace inferno::optimizers