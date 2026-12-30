#include "trainer.hpp"
#include "losses.hpp"

#include <cassert>
#include <print>

namespace inferno {
    Trainer::Trainer(NeuralNetwork& net, losses::Loss loss, float learning_rate)
        : net(net)
        , loss(loss)
        , learning_rate(learning_rate) {}

    float Trainer::step(const std::vector<float>& inputs, const std::vector<float>& targets) {
        auto predictions = net.forward(inputs);
        float loss_value = loss.value(predictions, targets);
        net.backward(loss.gradient(predictions, targets));
        net.update(learning_rate);
        return loss_value;
    }

    void Trainer::train(const Dataset& dataset, size_t epochs) {
        assert(!dataset.empty());
        for (size_t epoch = 0; epoch < epochs; ++epoch) {
            float total = 0.0f;
            for (const auto& sample : dataset)
                total += step(sample.inputs, sample.targets);
            std::println("epoch {}: loss {}", epoch, total / dataset.size());
        }
    }
} // namespace inferno
