#pragma once

#include <inferno/losses.hpp>
#include <inferno/nn.hpp>
#include <inferno/optimizers.hpp>

#include <vector>

namespace inferno {

    struct Sample {
        linalg::Vector inputs;
        linalg::Vector targets;
    };

    using Dataset = std::vector<Sample>;

    class Trainer {
    public:
        Trainer(NeuralNetwork& net, losses::Loss loss, optimizers::Optimizer& optimizer);
        float step(const linalg::Vector& inputs, const linalg::Vector& targets);
        void train(const Dataset& samples, size_t epochs);

    private:
        NeuralNetwork& net;
        losses::Loss loss;
        optimizers::Optimizer& optimizer;
    };
} // namespace inferno