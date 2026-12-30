#pragma once

#include "losses.hpp"
#include "nn.hpp"
#include "optimizers.hpp"

#include <vector>

namespace inferno {

    struct Sample {
        std::vector<float> inputs;
        std::vector<float> targets;
    };

    using Dataset = std::vector<Sample>;

    class Trainer {
    public:
        Trainer(NeuralNetwork& net, losses::Loss loss, optimizers::Optimizer& optimizer);
        float step(const std::vector<float>& inputs, const std::vector<float>& targets);
        void train(const Dataset& samples, size_t epochs);

    private:
        NeuralNetwork& net;
        losses::Loss loss;
        optimizers::Optimizer& optimizer;
    };
} // namespace inferno