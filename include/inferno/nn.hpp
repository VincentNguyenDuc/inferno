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
        linalg::Vector forward(const linalg::Vector& inputs);
        linalg::Vector backward(const linalg::Vector& gradient);
        std::vector<optimizers::Parameter> parameters();

    private:
        linalg::Matrix weights_;
        linalg::Matrix weight_gradients_;
        linalg::Vector biases_;
        linalg::Vector bias_gradients_;
        linalg::Vector last_inputs_;
        linalg::Vector last_sums_;
    };

    class NeuralNetwork {
    public:
        void add(Layer layer);
        linalg::Vector forward(const linalg::Vector& inputs);
        void backward(linalg::Vector&& gradient);
        std::vector<optimizers::Parameter> parameters();

    private:
        std::vector<Layer> layers;
    };
} // namespace inferno