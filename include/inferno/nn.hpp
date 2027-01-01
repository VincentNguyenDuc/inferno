#pragma once

#include <inferno/optimizers.hpp>
#include <inferno/tensor.hpp>

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

namespace inferno {

    // NeuralNetwork net(Linear<2, 16>(relu), Linear<16, 1>(identity));
    template <typename... Layers>
    class NeuralNetwork {
        static constexpr size_t count = sizeof...(Layers);
        static_assert(count > 0, "a network needs at least one layer");

        static constexpr std::array<size_t, count> input_sizes{Layers::input_size...};
        static constexpr std::array<size_t, count> output_sizes{Layers::output_size...};

        static constexpr bool sizes_match() {
            for (size_t i = 1; i < count; ++i)
                if (input_sizes[i] != output_sizes[i - 1])
                    return false;
            return true;
        }
        static_assert(sizes_match(), "each layer's input must match the previous layer's output");

    public:
        static constexpr size_t input_size = input_sizes.front();
        static constexpr size_t output_size = output_sizes.back();

        explicit NeuralNetwork(Layers... layers)
            : layers_(std::move(layers)...) {}

        Tensor<Dynamic, output_size> forward(const Tensor<Dynamic, input_size>& inputs) {
            return forward_from<0>(inputs);
        }

        void backward(const Tensor<Dynamic, output_size>& gradient) {
            backward_from<count - 1>(gradient);
        }

        std::vector<optimizers::Parameter> parameters() {
            std::vector<optimizers::Parameter> all;
            std::apply([&](auto&... layer) {
                (all.append_range(layer.parameters()), ...);
            }, layers_);
            return all;
        }

    private:
        // A loop over the layers. Each step has a different type, so it is
        // written as a function that calls itself with the next index.
        template <size_t I, typename Input>
        auto forward_from(const Input& input) {
            auto output = std::get<I>(layers_).forward(input);
            if constexpr (I + 1 < count)
                return forward_from<I + 1>(output);
            else
                return output;
        }

        template <size_t I, typename Gradient>
        void backward_from(const Gradient& gradient) {
            auto input_gradient = std::get<I>(layers_).backward(gradient);
            if constexpr (I > 0)
                backward_from<I - 1>(input_gradient);
        }

        std::tuple<Layers...> layers_;
    };

} // namespace inferno
