#include "nn.hpp"
#include "ops.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <ranges>
#include <utility>

namespace inferno {

    Neuron::Neuron(size_t input_size)
        : input_size(input_size)
        , weights(input_size)
        , weight_gradients(input_size)
        , bias(0.0f) {
        float stddev = std::sqrt(2.0f / input_size);
        std::ranges::generate(weights, [&] { return random::getNormal(0.0f, stddev); });
    }

    float Neuron::forward(const std::vector<float>& inputs) const {
        return bias + inferno::ops::dot(weights, inputs);
    }

    std::vector<float> Neuron::backward(const std::vector<float>& inputs, float delta) {
        std::vector<float> input_gradients(input_size);
        for (size_t i = 0; i < input_size; ++i) {
            weight_gradients[i] = delta * inputs[i];
            input_gradients[i] = delta * weights[i];
        }
        bias_gradient = delta;
        return input_gradients;
    }

    std::vector<optimizers::Parameter> Neuron::parameters() {
        return {{weights, weight_gradients}, {{&bias, 1}, {&bias_gradient, 1}}};
    }

    Layer::Layer(size_t input_size, size_t output_size, Activation activation)
        : input_size(input_size)
        , output_size(output_size)
        , activation(activation) {
        for (size_t i = 0; i < output_size; ++i)
            neurons.emplace_back(input_size);
    }

    std::vector<float> Layer::forward(const std::vector<float>& inputs) {
        last_inputs = inputs;
        last_sums.clear();
        std::vector<float> ans;
        for (const auto& neuron : neurons) {
            float sum = neuron.forward(inputs);
            last_sums.push_back(sum);
            ans.push_back(activation.value(sum));
        }
        return ans;
    }

    std::vector<float> Layer::backward(const std::vector<float>& gradient) {
        std::vector<float> input_gradients(input_size);
        for (size_t j = 0; j < output_size; ++j) {
            float delta = gradient[j] * activation.gradient(last_sums[j]);
            std::vector<float> from_neuron = neurons[j].backward(last_inputs, delta);
            for (size_t i = 0; i < input_size; ++i)
                input_gradients[i] += from_neuron[i];
        }
        return input_gradients;
    }

    std::vector<optimizers::Parameter> Layer::parameters() {
        std::vector<optimizers::Parameter> all;
        for (auto& neuron : neurons)
            all.append_range(neuron.parameters());
        return all;
    }

    void NeuralNetwork::add(Layer layer) {
        if (!layers.empty())
            assert(layer.input_size == layers.back().output_size);
        layers.push_back(std::move(layer));
    }

    std::vector<float> NeuralNetwork::forward(const std::vector<float>& inputs) {
        std::vector<float> current = inputs;
        for (Layer& layer : layers)
            current = layer.forward(current);
        return current;
    }

    void NeuralNetwork::backward(std::vector<float>&& gradient) {
        for (auto& layer : std::views::reverse(layers)) {
            gradient = layer.backward(gradient);
        }
    }
    std::vector<optimizers::Parameter> NeuralNetwork::parameters() {
        std::vector<optimizers::Parameter> all;
        for (auto& layer : layers)
            all.append_range(layer.parameters());
        return all;
    }
} // namespace inferno
