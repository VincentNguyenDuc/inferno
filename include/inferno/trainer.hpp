#pragma once

#include <inferno/optimizers.hpp>
#include <inferno/tensor.hpp>

#include <cassert>
#include <print>
#include <vector>

namespace inferno {

    template <size_t In, size_t Out>
    struct Sample {
        Tensor<Dynamic, In> inputs;
        Tensor<Dynamic, Out> targets;
    };

    template <size_t In, size_t Out>
    using Dataset = std::vector<Sample<In, Out>>;

    template <typename Network, typename Loss>
    class Trainer {
        static constexpr size_t In = Network::input_size;
        static constexpr size_t Out = Network::output_size;

    public:
        Trainer(Network& net, Loss loss, optimizers::Optimizer& optimizer)
            : net_(net)
            , loss_(loss)
            , optimizer_(optimizer) {}

        float step(const Tensor<Dynamic, In>& inputs, const Tensor<Dynamic, Out>& targets) {
            const auto predictions = net_.forward(inputs);
            const float loss_value = loss_.value(predictions, targets);
            net_.backward(loss_.gradient(predictions, targets));
            optimizer_.step(net_.parameters());
            return loss_value;
        }

        void train(const Dataset<In, Out>& dataset, size_t epochs) {
            assert(!dataset.empty());
            for (size_t epoch = 0; epoch < epochs; ++epoch) {
                float total = 0.0f;
                for (const auto& sample : dataset)
                    total += step(sample.inputs, sample.targets);
                std::println("epoch {}: loss {}", epoch, total / dataset.size());
            }
        }

    private:
        Network& net_;
        Loss loss_;
        optimizers::Optimizer& optimizer_;
    };

} // namespace inferno
