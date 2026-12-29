#pragma once

#include "losses.hpp"
#include "nn.hpp"

namespace inferno {

    class Trainer {
    public:
        Trainer(NeuralNetwork& net, losses::Loss loss, float learning_rate);
        float step(const std::vector<float>& inputs, const std::vector<float>& targets);

    private:
        NeuralNetwork& net;
        losses::Loss loss;
        float learning_rate;
    };
} // namespace inferno