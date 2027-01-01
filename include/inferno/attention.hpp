#pragma once

#include <inferno/linalg.hpp>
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
            q_ = linalg::matmul(x, query_weights_); // Q = X Wq
            k_ = linalg::matmul(x, key_weights_);   // K = X Wk
            v_ = linalg::matmul(x, value_weights_); // V = X Wv

            // S = Q K^T / sqrt(K)
            auto scores = linalg::scale(linalg::matmul(q_, linalg::transpose(k_)), scale_);
            hide_later_tokens(scores);

            a_ = linalg::softmax(scores);  // A = softmax(S)
            return linalg::matmul(a_, v_); // Y = A V
        }

        // The steps of forward, in reverse. dX means "gradient of the loss for X".
        Tensor<Dynamic, D> backward(const Tensor<Dynamic, K>& gradient) {
            // Y = A V
            const auto dv = linalg::matmul(linalg::transpose(a_), gradient);
            const auto da = linalg::matmul(gradient, linalg::transpose(v_));

            // A = softmax(S), then S = Q K^T / sqrt(K)
            const auto ds = linalg::scale(softmax_backward(da), scale_);
            const auto dq = linalg::matmul(ds, k_);
            const auto dk = linalg::matmul(linalg::transpose(ds), q_);

            // Q = X Wq, K = X Wk, V = X Wv
            const auto xt = linalg::transpose(x_);
            query_gradients_ = linalg::matmul(xt, dq);
            key_gradients_ = linalg::matmul(xt, dk);
            value_gradients_ = linalg::matmul(xt, dv);

            // X is used three times, so its three gradients add up.
            const auto from_q = linalg::matmul(dq, linalg::transpose(query_weights_));
            const auto from_k = linalg::matmul(dk, linalg::transpose(key_weights_));
            const auto from_v = linalg::matmul(dv, linalg::transpose(value_weights_));
            return linalg::add(linalg::add(from_q, from_k), from_v);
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
