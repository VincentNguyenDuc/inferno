#include "losses.hpp"
#include "nn.hpp"
#include "ops.hpp"
#include "trainer.hpp"
#include <print>
#include <vector>

int main() {
    inferno::NeuralNetwork net;
    net.add(inferno::Layer(2, 8, inferno::activations::relu));
    net.add(inferno::Layer(8, 1, inferno::activations::identity));

    std::vector<float> inputs = {1.0f, 0.0f};
    std::vector<float> targets = {1.0f};

    std::println("predictions: {}", net.forward(inputs));

    inferno::Trainer trainer(net, inferno::losses::mse, 0.1f);
    std::println("loss: {}", trainer.step(inputs, targets));
}