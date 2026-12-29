#include "trainer.hpp"

Trainer::Trainer(NeuralNetwork& net, LossFn loss, float learning_rate)
    : net(net)
    , loss(loss)
    , learning_rate(learning_rate) {}

float Trainer::step(const std::vector<float>& inputs, const std::vector<float>& targets) {
    // Forward
    auto predictions = net.forward(inputs);

    // Loss
    float losses = loss(predictions, targets);

    // TODO: Backward

    // TODO: Update

    return losses;
}
