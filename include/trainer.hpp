#pragma once

#include "nn.hpp"
#include <functional>

using LossFn = std::function<float(const std::vector<float>&, const std::vector<float>&)>;

class Trainer {
public:
    Trainer(NeuralNetwork& net, LossFn loss, float learning_rate);
    float step(const std::vector<float>& inputs, const std::vector<float>& targets);

private:
    NeuralNetwork& net;
    LossFn loss;
    float learning_rate;
};