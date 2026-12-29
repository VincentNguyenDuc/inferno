#pragma once

#include "ops.hpp"
#include <functional>
#include <vector>

class Neuron {
public:
    size_t size;
    std::vector<float> weights;
    float bias;
    std::function<float(float)> activate;
    Neuron(
        size_t size,
        std::vector<float> weights,
        float bias,
        std::function<float(float)> activate = inferno::ops::relu
    )
        : size(size)
        , weights(weights)
        , bias(bias)
        , activate(activate) {}
    float forward(std::vector<float>& input);
};

class Layer {};

class NeuralNetwork {};
