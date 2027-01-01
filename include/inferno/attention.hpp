#pragma once

#include <inferno/ops.hpp>
#include <inferno/optimizers.hpp>
#include <inferno/random.hpp>
#include <inferno/tensor.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace inferno {

    // One attention head. One row per token: T x D -> T x K
    template <size_t D, size_t K>
    class Attention {
    public:
        static constexpr size_t input_size = D;
        static constexpr size_t output_size = K;

        Attention() {
            const float stddev = 1.0f / std::sqrt(static_cast<float>(D));
            for (auto* weights : {&query_weights_, &key_weights_, &value_weights_})
                for (float& w : weights->values())
                    w = random::getNormal(0.0f, stddev);
        }

        Tensor<Dynamic, K> forward(const Tensor<Dynamic, D>& x) {
            x_ = x;
            q_ = ops::matmul(x, query_weights_); // Q = X Wq
            k_ = ops::matmul(x, key_weights_);   // K = X Wk
            v_ = ops::matmul(x, value_weights_); // V = X Wv

            // S = Q K^T / sqrt(K)
            auto scores = ops::scale(ops::matmul(q_, ops::transpose(k_)), scale_);
            hide_later_tokens(scores);

            a_ = ops::softmax(scores);  // A = softmax(S)
            return ops::matmul(a_, v_); // Y = A V
        }

        // The steps of forward, in reverse. dX means "gradient of the loss for X".
        Tensor<Dynamic, D> backward(const Tensor<Dynamic, K>& gradient) {
            // Y = A V
            const auto dv = ops::matmul(ops::transpose(a_), gradient);
            const auto da = ops::matmul(gradient, ops::transpose(v_));

            // A = softmax(S), then S = Q K^T / sqrt(K)
            const auto ds = ops::scale(softmax_backward(da), scale_);
            const auto dq = ops::matmul(ds, k_);
            const auto dk = ops::matmul(ops::transpose(ds), q_);

            // Q = X Wq, K = X Wk, V = X Wv
            const auto xt = ops::transpose(x_);
            query_gradients_ = ops::matmul(xt, dq);
            key_gradients_ = ops::matmul(xt, dk);
            value_gradients_ = ops::matmul(xt, dv);

            // X is used three times, so its three gradients add up.
            const auto from_q = ops::matmul(dq, ops::transpose(query_weights_));
            const auto from_k = ops::matmul(dk, ops::transpose(key_weights_));
            const auto from_v = ops::matmul(dv, ops::transpose(value_weights_));
            return ops::add(ops::add(from_q, from_k), from_v);
        }

        std::vector<optimizers::Parameter> parameters() {
            return {
                {query_weights_.values(), query_gradients_.values()},
                {key_weights_.values(), key_gradients_.values()},
                {value_weights_.values(), value_gradients_.values()},
            };
        }

    private:
        using Square = Tensor<Dynamic, Dynamic>; // T x T
        using Inputs = Tensor<Dynamic, D>;
        using Heads = Tensor<Dynamic, K>;

        // Token r may only look at tokens 0..r. softmax turns -infinity into 0.
        static void hide_later_tokens(Square& scores) {
            for (size_t r = 0; r < scores.size(0); ++r)
                for (size_t c = r + 1; c < scores.size(1); ++c)
                    scores[r, c] = -std::numeric_limits<float>::infinity();
        }

        // For each row: ds = a * (da - dot(a, da))
        Square softmax_backward(const Square& da) const {
            Square ds(da.shape());
            for (size_t r = 0; r < da.size(0); ++r) {
                float average = 0.0f;
                for (size_t c = 0; c < da.size(1); ++c)
                    average += a_[r, c] * da[r, c];
                for (size_t c = 0; c < da.size(1); ++c)
                    ds[r, c] = a_[r, c] * (da[r, c] - average);
            }
            return ds;
        }

        static inline const float scale_ = 1.0f / std::sqrt(static_cast<float>(K));

        Tensor<D, K> query_weights_, key_weights_, value_weights_;
        Tensor<D, K> query_gradients_, key_gradients_, value_gradients_;

        // Saved by forward for backward. No rows until the first forward.
        Inputs x_{typename Inputs::Shape(0)};
        Heads q_{typename Heads::Shape(0)};
        Heads k_{typename Heads::Shape(0)};
        Heads v_{typename Heads::Shape(0)};
        Square a_{typename Square::Shape(0, 0)};
    };

} // namespace inferno
