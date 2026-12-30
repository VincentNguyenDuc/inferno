#include "activations.hpp"
#include "losses.hpp"
#include "nn.hpp"
#include "trainer.hpp"

#include <print>
#include <vector>

int main() {
    inferno::NeuralNetwork net;
    net.add(inferno::Layer(2, 8, inferno::activations::relu));
    net.add(inferno::Layer(8, 1, inferno::activations::identity));

    // XOR: 1 when exactly one input is 1
    const std::vector<inferno::Sample> samples = {
        {{0.0f, 0.0f}, {0.0f}},
        {{0.0f, 1.0f}, {1.0f}},
        {{1.0f, 0.0f}, {1.0f}},
        {{1.0f, 1.0f}, {0.0f}},
    };

    inferno::Trainer trainer(net, inferno::losses::mse, 0.05f);
    trainer.train(samples, 500);

    for (const auto& example : samples)
        std::println(
            "{} -> {}, target {}", example.inputs, net.forward(example.inputs), example.targets
        );
}