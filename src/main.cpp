#include "activations.hpp"
#include "losses.hpp"
#include "nn.hpp"
#include "trainer.hpp"

#include <print>

int main() {
    inferno::NeuralNetwork net;
    net.add(inferno::Layer(2, 16, inferno::activations::relu));
    net.add(inferno::Layer(16, 1, inferno::activations::identity));

    // XOR: 1 when exactly one input is 1
    const inferno::Dataset dataset = {
        {{0.0f, 0.0f}, {0.0f}},
        {{0.0f, 1.0f}, {1.0f}},
        {{1.0f, 0.0f}, {1.0f}},
        {{1.0f, 1.0f}, {0.0f}},
    };

    inferno::Trainer trainer(net, inferno::losses::mse, 0.05f);
    trainer.train(dataset, 500);

    for (const auto& sample : dataset)
        std::println(
            "{} -> {}, target {}", sample.inputs, net.forward(sample.inputs), sample.targets
        );
}