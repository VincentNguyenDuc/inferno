#include "trainer.hpp"
#include "losses.hpp"

namespace inferno {
    Trainer::Trainer(NeuralNetwork& net, losses::Loss loss, float learning_rate)
        : net(net)
        , loss(loss)
        , learning_rate(learning_rate) {}

    float Trainer::step(const std::vector<float>& inputs, const std::vector<float>& targets) {
        // Forward
        auto predictions = net.forward(inputs);

        // Loss
        float losses = loss.value(predictions, targets);

        // TODO: Backward

        // TODO: Update

        return losses;
    }
} // namespace inferno
