#include <inferno/inferno.hpp>

#include <print>
#include <string_view>

using namespace inferno;

void run(std::string_view name, optimizers::Optimizer& optimizer, const Dataset<2, 1>& dataset) {
    random::engine.seed(42); // same starting weights for every optimizer

    Linear<2, 16> hidden(activations::relu);
    Linear<16, 1> output(activations::identity);
    NeuralNetwork net(hidden, output);

    std::println("=== {} ===", name);
    Trainer trainer(net, losses::mse, optimizer);
    trainer.train(dataset, 100);

    for (const auto& sample : dataset) {
        const auto prediction = net.forward(sample.inputs);
        std::println(
            "{} -> {}, target {}",
            sample.inputs.values(),
            prediction.values(),
            sample.targets.values()
        );
    }
}

int main() {
    // XOR: 1 when exactly one input is 1. Each sample is one row.
    const Dataset<2, 1> dataset = {
        {Tensor<1, 2>{0, 0}, Tensor<1, 1>{0}},
        {Tensor<1, 2>{0, 1}, Tensor<1, 1>{1}},
        {Tensor<1, 2>{1, 0}, Tensor<1, 1>{1}},
        {Tensor<1, 2>{1, 1}, Tensor<1, 1>{0}},
    };

    optimizers::SGD sgd(0.05f);
    optimizers::Momentum momentum(0.005f);
    optimizers::Adam adam(0.01f);

    run("SGD", sgd, dataset);
    run("Momentum", momentum, dataset);
    run("Adam", adam, dataset);
}
