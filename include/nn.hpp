#pragma once

#include "activations.hpp"
#include "ops.hpp"
#include "optimizers.hpp"
#include "random.hpp"
#include <vector>

namespace inferno {

    class Neuron {
    public:
        size_t input_size;
        Neuron(size_t input_size);
        float forward(const std::vector<float>& inputs) const;
        std::vector<float> backward(const std::vector<float>& inputs, float delta);
        std::vector<optimizers::Parameter> parameters();

    private:
        std::vector<float> weights;
        std::vector<float> weight_gradients;
        float bias;
        float bias_gradient = 0.0f;
    };

    class Layer {
        using Activation = inferno::activations::Activation;

    public:
        size_t input_size;
        size_t output_size;
        Activation activation;
        Layer(size_t input_size, size_t output_size, Activation activation);
        std::vector<float> forward(const std::vector<float>& inputs);
        std::vector<float> backward(const std::vector<float>& gradient);
        std::vector<optimizers::Parameter> parameters();

    private:
        std::vector<Neuron> neurons;
        std::vector<float> last_inputs;
        std::vector<float> last_sums;
    };

    class NeuralNetwork {
    public:
        void add(Layer layer);
        std::vector<float> forward(const std::vector<float>& inputs);
        void backward(std::vector<float>&& gradient);
        std::vector<optimizers::Parameter> parameters();

    private:
        std::vector<Layer> layers;
    };
} // namespace inferno