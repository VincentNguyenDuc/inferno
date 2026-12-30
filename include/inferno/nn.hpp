#pragma once

#include <inferno/activations.hpp>
#include <inferno/linalg.hpp>
#include <inferno/optimizers.hpp>
#include <inferno/random.hpp>
#include <vector>

namespace inferno {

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
        std::vector<std::vector<float>> weights_;
        std::vector<std::vector<float>> weight_gradients_;
        std::vector<float> biases_;
        std::vector<float> bias_gradients_;
        std::vector<float> last_inputs_;
        std::vector<float> last_sums_;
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