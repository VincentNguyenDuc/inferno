#include "neural_networks.hpp"
#include <iostream>
#include <vector>

int main(int, char**) {
    std::vector<float> weights = {1.0, 2.0, 3.0, 4.0};
    std::vector<float> inputs = {1.0, 2.0, 3.0, 4.0};
    Neuron neuron{4, weights, 1.0};
    std::cout << neuron.forward(inputs) << std::endl;
}
