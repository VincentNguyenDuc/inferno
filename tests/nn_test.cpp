#include <gtest/gtest.h>
#include <inferno/inferno.hpp>

#include <cmath>

using namespace inferno;

namespace {

    // tanh is smooth. ReLU's corner at 0 can throw off the numerical estimate.
    const activations::Activation smooth([](float x) { return std::tanh(x); }, [](float x) {
        return 1.0f - std::tanh(x) * std::tanh(x);
    });

    // Compares the gradients from backward() with numerical ones: nudge each
    // weight up and down a little, and measure how much the loss changes.
    template <typename Network>
    void check_gradients(
        Network& net,
        const Tensor<Dynamic, Network::input_size>& inputs,
        const Tensor<Dynamic, Network::output_size>& targets
    ) {
        auto loss = [&] { return losses::mse.value(net.forward(inputs), targets); };
        net.backward(losses::mse.gradient(net.forward(inputs), targets));

        const float step = 0.01f;
        for (auto& parameter : net.parameters()) {
            for (size_t i = 0; i < parameter.values.size(); ++i) {
                const float original = parameter.values[i];
                parameter.values[i] = original + step;
                const float loss_up = loss();
                parameter.values[i] = original - step;
                const float loss_down = loss();
                parameter.values[i] = original;

                const float numerical = (loss_up - loss_down) / (2 * step);
                EXPECT_NEAR(parameter.gradients[i], numerical, 0.002f);
            }
        }
    }

} // namespace

TEST(NeuralNetwork, LinearGradients) {
    random::engine.seed(42);
    NeuralNetwork net(
        Linear<3, 8>(smooth), Linear<8, 5>(smooth), Linear<5, 2>(activations::identity)
    );
    check_gradients(
        net, Tensor<2, 3>{0.5f, -1.0f, 2.0f, 1.0f, 0.3f, -0.7f}, Tensor<2, 2>{1, -0.5f, 0.2f, 0.8f}
    );
}

TEST(NeuralNetwork, AttentionGradients) {
    random::engine.seed(42);
    // The first Linear also checks the gradient that Attention passes back.
    NeuralNetwork net(Linear<3, 4>(smooth), Attention<4, 3>(), Linear<3, 2>(activations::identity));
    check_gradients(
        net,
        Tensor<3, 3>{0.5f, -1.0f, 2.0f, 1.0f, 0.3f, -0.7f, -0.4f, 0.8f, 0.1f},
        Tensor<3, 2>{1, -0.5f, 0.2f, 0.8f, -1, 0.4f}
    );
}

TEST(Attention, TokensDoNotSeeLaterTokens) {
    random::engine.seed(42);
    Attention<2, 3> attention;
    const auto before = attention.forward(Tensor<3, 2>{1, 2, 3, 4, 5, 6});
    const auto after = attention.forward(Tensor<3, 2>{1, 2, 3, 4, -7, 9}); // last token changed

    for (size_t c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ((before[0, c]), (after[0, c]));
        EXPECT_FLOAT_EQ((before[1, c]), (after[1, c]));
        EXPECT_NE((before[2, c]), (after[2, c]));
    }
}

TEST(Attention, WorkedExample) {
    Attention<2, 2> attention;
    for (auto& parameter : attention.parameters()) { // Wq = Wk = Wv = identity
        parameter.values[0] = parameter.values[3] = 1;
        parameter.values[1] = parameter.values[2] = 0;
    }
    const auto y = attention.forward(Tensor<2, 2>{1, 0, 1, 1});
    EXPECT_NEAR((y[0, 0]), 1.0f, 1e-4f);
    EXPECT_NEAR((y[0, 1]), 0.0f, 1e-4f);
    EXPECT_NEAR((y[1, 0]), 1.0f, 1e-4f);
    EXPECT_NEAR((y[1, 1]), 0.6698f, 1e-4f);
}
