#pragma once

#include "ops.hpp"
#include "random.hpp"
#include <algorithm>
#include <functional>
#include <random>
#include <vector>

namespace inferno {
    using ActFn = std::function<float(float)>;

    class Neuron {
    public:
        size_t input_size;
        Neuron(size_t input_size);
        float forward(const std::vector<float>& inputs) const;

    private:
        std::vector<float> weights;
        float bias;
    };

    class Layer {
    public:
        size_t input_size;
        size_t output_size;
        ActFn activate;
        Layer(size_t input_size, size_t output_size, ActFn activate = inferno::ops::relu);
        std::vector<float> forward(const std::vector<float>& inputs) const;

    private:
        std::vector<Neuron> neurons;
    };

    class NeuralNetwork {
    public:
        void add(Layer layer);
        std::vector<float> forward(const std::vector<float>& inputs) const;

    private:
        std::vector<Layer> layers;
    };
} // namespace inferno