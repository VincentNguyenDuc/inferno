#pragma once

#include <inferno/activations.hpp>
#include <inferno/linalg.hpp>
#include <inferno/optimizers.hpp>
#include <inferno/random.hpp>
#include <inferno/tensor.hpp>

#include <cmath>
#include <utility>
#include <vector>

namespace inferno {

    // Every row of the input goes through the same weights: T x In -> T x Out
    template <size_t In, size_t Out>
    class Linear {
    public:
        static constexpr size_t input_size = In;
        static constexpr size_t output_size = Out;

        explicit Linear(activations::Activation activation)
            : activation_(std::move(activation)) {
            const float stddev = std::sqrt(2.0f / In);
            for (float& w : weights_.values())
                w = random::getNormal(0.0f, stddev);
        }

        Tensor<Dynamic, Out> forward(const Tensor<Dynamic, In>& inputs) {
            last_inputs_ = inputs;
            last_sums_ =
                linalg::add_to_rows(linalg::matmul(inputs, weights_), biases_); // Z = X W + b
            return linalg::map(activation_.value, last_sums_);                  // A = f(Z)
        }

        Tensor<Dynamic, In> backward(const Tensor<Dynamic, Out>& gradient) {
            const auto slopes = linalg::map(activation_.gradient, last_sums_);
            const auto delta = linalg::hadamard(gradient, slopes); // D = G * f'(Z)
            weight_gradients_ =
                linalg::matmul(linalg::transpose(last_inputs_), delta); // dW = X^T D
            bias_gradients_ = linalg::sum_rows(delta);                  // db = sum of D's rows
            return linalg::matmul(delta, linalg::transpose(weights_));  // dX = D W^T
        }

        std::vector<optimizers::Parameter> parameters() {
            return {
                {weights_.values(), weight_gradients_.values()},
                {biases_.values(), bias_gradients_.values()},
            };
        }

    private:
        activations::Activation activation_;
        Tensor<In, Out> weights_;
        Tensor<In, Out> weight_gradients_;
        Tensor<Out> biases_;
        Tensor<Out> bias_gradients_;

        // Saved by forward for backward. No rows until the first forward.
        using Inputs = Tensor<Dynamic, In>;
        using Sums = Tensor<Dynamic, Out>;
        Inputs last_inputs_{typename Inputs::Shape(0)};
        Sums last_sums_{typename Sums::Shape(0)};
    };

} // namespace inferno
