#include "activations.hpp"
#include "losses.hpp"
#include "nn.hpp"
#include "optimizers.hpp"
#include "random.hpp"
#include "trainer.hpp"

#include <print>
#include <string_view>

void run(
    std::string_view name,
    inferno::optimizers::Optimizer& optimizer,
    const inferno::Dataset& dataset
) {
    inferno::random::engine.seed(42); // same starting weights for every optimizer

    inferno::NeuralNetwork net;
    net.add(inferno::Layer(2, 16, inferno::activations::relu));
    net.add(inferno::Layer(16, 1, inferno::activations::identity));

    std::println("=== {} ===", name);
    inferno::Trainer trainer(net, inferno::losses::mse, optimizer);
    trainer.train(dataset, 500);

    for (const auto& sample : dataset)
        std::println(
            "{} -> {}, target {}", sample.inputs, net.forward(sample.inputs), sample.targets
        );
}

int main() {
    // XOR: 1 when exactly one input is 1
    const inferno::Dataset dataset = {
        {{0.0f, 0.0f}, {0.0f}},
        {{0.0f, 1.0f}, {1.0f}},
        {{1.0f, 0.0f}, {1.0f}},
        {{1.0f, 1.0f}, {0.0f}},
    };

    inferno::optimizers::SGD sgd(0.05f);
    inferno::optimizers::Momentum momentum(0.005f);
    inferno::optimizers::Adam adam(0.01f);

    run("SGD", sgd, dataset);
    run("Momentum", momentum, dataset);
    run("Adam", adam, dataset);
}