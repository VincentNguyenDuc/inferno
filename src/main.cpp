#include "nn.hpp"
#include "ops.hpp"
#include "trainer.hpp"
#include <print>
#include <vector>

int main() {
    NeuralNetwork net;
    net.add(Layer(2, 8, inferno::ops::relu));
    net.add(Layer(8, 1, inferno::ops::identity));

    std::vector<float> inputs = {1.0f, 0.0f};
    std::vector<float> targets = {1.0f};

    std::println("predictions: {}", net.forward(inputs));

    Trainer trainer(net, inferno::ops::mse, 0.1f);
    std::println("loss: {}", trainer.step(inputs, targets));
}