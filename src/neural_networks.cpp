#include "neural_networks.hpp"
#include "ops.hpp"

float Neuron::forward(const std::vector<float>& inputs) const {
    return activate(bias + inferno::ops::dot(weights, inputs));
}

std::vector<float> Layer::forward(const std::vector<float>& inputs) const {
    std::vector<float> ans;

    for (const auto& neuron : neurons) {
        ans.push_back(neuron.forward(inputs));
    }

    return ans;
}