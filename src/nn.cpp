#include "nn.hpp"
#include "ops.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <ranges>
#include <utility>

namespace inferno {

    Layer::Layer(size_t input_size, size_t output_size, Activation activation)
        : input_size(input_size)
        , output_size(output_size)
        , activation(activation)
        , weights_(output_size, std::vector<float>(input_size))
        , weight_gradients_(output_size, std::vector<float>(input_size))
        , bias_(output_size, 0.0f)
        , bias_gradients_(output_size, 0.0f) {
        float stddev = std::sqrt(2.0f / input_size);
        for (auto& row : weights_)
            for (auto& w : row)
                w = random::getNormal(0.0f, stddev);
    }

    std::vector<float> Layer::forward(const std::vector<float>& inputs) {
        last_inputs_ = inputs;
        last_sums_.clear();
        std::vector<float> ans;
        for (size_t i = 0; i < output_size; ++i) {
            const auto& neuron = weights_[i];
            float sum = bias_[i] + inferno::ops::dot(neuron, inputs);
            last_sums_.push_back(sum);
            ans.push_back(activation.value(sum));
        }
        return ans;
    }

    std::vector<float> Layer::backward(const std::vector<float>& gradient) {
        std::vector<float> input_gradients(input_size);
        for (size_t j = 0; j < output_size; ++j) {
            float delta = gradient[j] * activation.gradient(last_sums_[j]);
            std::vector<float> from_neuron(input_size);
            for (size_t i = 0; i < input_size; ++i) {
                weight_gradients_[j][i] = delta * last_inputs_[i];
                from_neuron[i] = delta * weights_[j][i];
            }
            bias_gradients_[j] = delta;
            for (size_t i = 0; i < input_size; ++i)
                input_gradients[i] += from_neuron[i];
        }
        return input_gradients;
    }

    std::vector<optimizers::Parameter> Layer::parameters() {
        std::vector<optimizers::Parameter> all;
        all.reserve(weights_.size() + 1);
        for (std::size_t j = 0; j < weights_.size(); ++j)
            all.push_back({weights_[j], weight_gradients_[j]});
        all.push_back({bias_, bias_gradients_});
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
