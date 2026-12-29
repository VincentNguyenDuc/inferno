#pragma once

#include "ops.hpp"
#include <functional>
#include <vector>

class Neuron {
public:
    size_t size;
    float bias;
    std::vector<float> weights;
    std::function<float(float)> activate;
    Neuron(
        size_t size,
        float bias,
        std::vector<float> weights,
        std::function<float(float)> activate = inferno::ops::relu
    )
        : size(size)
        , bias(bias)
        , weights(weights)
        , activate(activate) {}
    float forward(const std::vector<float>& inputs) const;
};

class Layer {
public:
    size_t size;
    std::vector<Neuron> neurons;
    Layer(size_t size, std::vector<Neuron> neurons)
        : size(size)
        , neurons(neurons) {}
    std::vector<float> forward(const std::vector<float>& inputs) const;
};

class NeuralNetwork {};
