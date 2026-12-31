#include <gtest/gtest.h>
#include <inferno/inferno.hpp>

#include <cmath>

using namespace inferno;

// Compares the gradients from backward() with numerical ones: nudge each
// weight up and down a little, and measure how much the loss changes.
TEST(NeuralNetwork, BackwardMatchesNumericalGradient) {
    random::engine.seed(42);

    // tanh is smooth. ReLU's corner at 0 can throw off the numerical estimate.
    activations::Activation tanh([](float x) { return std::tanh(x); }, [](float x) {
        return 1.0f - std::tanh(x) * std::tanh(x);
    });

    // Two hidden layers with several neurons each. XOR's network is too small
    // to notice if backward passes a wrong gradient to an earlier layer.
    NeuralNetwork net;
    net.add(Layer(3, 8, tanh));
    net.add(Layer(8, 5, tanh));
    net.add(Layer(5, 2, activations::identity));

    const linalg::Vector inputs{0.5f, -1.0f, 2.0f};
    const linalg::Vector targets{1.0f, -0.5f};
    auto loss = [&] { return losses::mse_value(net.forward(inputs), targets); };

    net.backward(losses::mse_gradient(net.forward(inputs), targets));

    const float step = 0.01f;
    for (auto& parameter : net.parameters()) {
        for (size_t i = 0; i < parameter.values.size(); ++i) {
            float original = parameter.values[i];
            parameter.values[i] = original + step;
            float loss_up = loss();
            parameter.values[i] = original - step;
            float loss_down = loss();
            parameter.values[i] = original;

            float numerical = (loss_up - loss_down) / (2 * step);
            EXPECT_NEAR(parameter.gradients[i], numerical, 0.01f);
        }
    }
}
