#include <inferno/linalg.hpp>
#include <inferno/nn.hpp>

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
        , weights_(output_size, input_size)
        , weight_gradients_(output_size, input_size)
        , biases_(output_size)
        , bias_gradients_(output_size) {
        float stddev = std::sqrt(2.0f / input_size);
        for (size_t j = 0; j < output_size; ++j)
            for (auto& w : weights_[j])
                w = random::getNormal(0.0f, stddev);
    }

    linalg::Vector Layer::forward(const linalg::Vector& inputs) {
        last_inputs_ = inputs;
        last_sums_ = linalg::add(linalg::matvec(weights_, inputs), biases_); // z = Wx + b
        return linalg::map(activation.value, last_sums_);                    // a = f(z)
    }

    linalg::Vector Layer::backward(const linalg::Vector& gradient) {
        auto slopes = linalg::map(activation.gradient, last_sums_);
        auto delta = linalg::hadamard(gradient, slopes);           // δ  = g ⊙ f'(z)
        weight_gradients_ = linalg::outer(delta, last_inputs_);    // dW = δxᵀ
        bias_gradients_ = delta;                                   // db = δ
        return linalg::matvec(linalg::transpose(weights_), delta); // Wᵀδ
    }

    std::vector<optimizers::Parameter> Layer::parameters() {
        std::vector<optimizers::Parameter> all;
        all.reserve(weights_.rows() + 1);
        for (size_t j = 0; j < weights_.rows(); ++j)
            all.push_back({weights_[j], weight_gradients_[j]});
        all.push_back({biases_, bias_gradients_});
        return all;
    }

    void NeuralNetwork::add(Layer layer) {
        if (!layers.empty())
            assert(layer.input_size == layers.back().output_size);
        layers.push_back(std::move(layer));
    }

    linalg::Vector NeuralNetwork::forward(const linalg::Vector& inputs) {
        linalg::Vector current = inputs;
        for (Layer& layer : layers)
            current = layer.forward(current);
        return current;
    }

    void NeuralNetwork::backward(linalg::Vector&& gradient) {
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
