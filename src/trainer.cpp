#include "trainer.hpp"
#include "losses.hpp"

namespace inferno {
    Trainer::Trainer(NeuralNetwork& net, losses::Loss loss, float learning_rate)
        : net(net)
        , loss(loss)
        , learning_rate(learning_rate) {}

    float Trainer::step(const std::vector<float>& inputs, const std::vector<float>& targets) {
        auto predictions = net.forward(inputs);
        float losses_value = loss.value(predictions, targets);
        net.backward(loss.gradient(predictions, targets));
        net.update(learning_rate);
        return losses_value;
    }
} // namespace inferno
