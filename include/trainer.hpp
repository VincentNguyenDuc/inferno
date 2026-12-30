#pragma once

#include "losses.hpp"
#include "nn.hpp"

namespace inferno {

    struct Sample {
        std::vector<float> inputs;
        std::vector<float> targets;
    };

    using Dataset = std::vector<Sample>;

    class Trainer {
    public:
        Trainer(NeuralNetwork& net, losses::Loss loss, float learning_rate);
        float step(const std::vector<float>& inputs, const std::vector<float>& targets);
        void train(const Dataset& samples, size_t epochs);

    private:
        NeuralNetwork& net;
        losses::Loss loss;
        float learning_rate;
    };
} // namespace inferno