#include "nn.hpp"
#include "ops.hpp"

#include <algorithm>

namespace inferno {

    Neuron::Neuron(size_t input_size)
        : input_size(input_size)
        , bias(0.0f) {
        float stddev = std::sqrt(2.0f / input_size);
        std::ranges::generate(weights, [&] { return random::getNormal(0.0f, stddev); });
    }

    float Neuron::forward(const std::vector<float>& inputs) const {
        return bias + inferno::ops::dot(weights, inputs);
    }

    Layer::Layer(size_t input_size, size_t output_size, Activation activation)
        : input_size(input_size)
        , output_size(output_size)
        , activation(activation) {
        for (size_t i = 0; i < output_size; ++i)
            neurons.emplace_back(input_size);
    }

    std::vector<float> Layer::forward(const std::vector<float>& inputs) const {
        std::vector<float> ans;

        for (const auto& neuron : neurons) {
            ans.push_back(activation.value(neuron.forward(inputs)));
        }

        return ans;
    }

    void NeuralNetwork::add(Layer layer) { layers.push_back(layer); }

    std::vector<float> NeuralNetwork::forward(const std::vector<float>& inputs) const {
        std::vector<float> current = inputs;
        for (const Layer& layer : layers)
            current = layer.forward(current);
        return current;
    }
} // namespace inferno
