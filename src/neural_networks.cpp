#include "neural_networks.hpp"
#include "ops.hpp"

float Neuron::forward(std::vector<float>& inputs) {
    return activate(bias + inferno::ops::dot(weights, inputs));
}