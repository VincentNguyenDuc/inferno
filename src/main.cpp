#include "neural_networks.hpp"
#include <print>
#include <vector>

int main(int, char**) {
    std::vector<float> inputs = {1.0, 2.0, 3.0, 4.0};
    Neuron neuron1{4, 1.0, {1.0, 2.0, 3.0, 4.0}};
    Neuron neuron2{4, 1.0, {1.0, 2.0, 3.0, 4.0}};
    Neuron neuron3{4, 1.0, {1.0, 2.0, 3.0, 4.0}};
    Neuron neuron4{4, 1.0, {1.0, 2.0, 3.0, 4.0}};

    Layer layer{4, {neuron1, neuron2, neuron3, neuron4}};

    std::println("{}", layer.forward(inputs));
}
