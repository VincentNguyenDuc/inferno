#pragma once

#include <inferno/tensor.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>

namespace inferno::linalg {

    float dot(std::span<const float> a, std::span<const float> b);

    template <AnyTensor T>
    T add(const T& a, const T& b) {
        assert(a.shape() == b.shape());
        T result(a.shape());
        for (size_t i = 0; i < result.values().size(); ++i)
            result.values()[i] = a.values()[i] + b.values()[i];
        return result;
    }

    template <AnyTensor T>
    T hadamard(const T& a, const T& b) {
        assert(a.shape() == b.shape());
        T result(a.shape());
        for (size_t i = 0; i < result.values().size(); ++i)
            result.values()[i] = a.values()[i] * b.values()[i];
        return result;
    }

    template <AnyTensor T>
    T scale(const T& t, float factor) {
        T result(t.shape());
        for (size_t i = 0; i < result.values().size(); ++i)
            result.values()[i] = t.values()[i] * factor;
        return result;
    }

    template <AnyTensor T>
    T map(const std::function<float(float)>& f, const T& t) {
        T result(t.shape());
        for (size_t i = 0; i < result.values().size(); ++i)
            result.values()[i] = f(t.values()[i]);
        return result;
    }

    // Adds vec to every row of mat.
    template <size_t R, size_t C>
    Tensor<R, C> add_to_rows(const Tensor<R, C>& mat, const Tensor<C>& vec) {
        assert(mat.size(1) == vec.size(0));
        Tensor<R, C> result(mat.shape());
        for (size_t r = 0; r < mat.size(0); ++r)
            for (size_t c = 0; c < mat.size(1); ++c)
                result[r, c] = mat[r, c] + vec[c];
        return result;
    }

    // Adds all rows together: [[1, 2], [3, 4]] -> [4, 6]
    template <size_t R, size_t C>
    Tensor<C> sum_rows(const Tensor<R, C>& mat) {
        Tensor<C> result(typename Tensor<C>::Shape(mat.size(1)));
        for (size_t r = 0; r < mat.size(0); ++r)
            for (size_t c = 0; c < mat.size(1); ++c)
                result[c] += mat[r, c];
        return result;
    }

    template <size_t R, size_t C>
    Tensor<C, R> transpose(const Tensor<R, C>& mat) {
        Tensor<C, R> result(typename Tensor<C, R>::Shape(mat.size(1), mat.size(0)));
        for (size_t r = 0; r < mat.size(0); ++r)
            for (size_t c = 0; c < mat.size(1); ++c)
                result[c, r] = mat[r, c];
        return result;
    }

    // (N x K) (K x P) -> N x P
    template <size_t N, size_t K1, size_t K2, size_t P>
        requires(compatible(K1, K2))
    Tensor<N, P> matmul(const Tensor<N, K1>& a, const Tensor<K2, P>& b) {
        assert(a.size(1) == b.size(0));
        Tensor<N, P> result(typename Tensor<N, P>::Shape(a.size(0), b.size(1)));

        // Loop interchange
        for (size_t r = 0; r < a.size(0); ++r)
            for (size_t k = 0; k < a.size(1); ++k)
                for (size_t c = 0; c < b.size(1); ++c)
                    result[r, c] += a[r, k] * b[k, c];

        return result;
    }

    // Each row on its own: every row of the result sums to 1.
    template <size_t R, size_t C>
    Tensor<R, C> softmax(const Tensor<R, C>& scores) {
        Tensor<R, C> result(scores.shape());
        for (size_t r = 0; r < scores.size(0); ++r) {
            float max = scores[r, 0];
            for (size_t c = 1; c < scores.size(1); ++c)
                max = std::max(max, scores[r, c]);

            float sum = 0.0f;
            for (size_t c = 0; c < scores.size(1); ++c) {
                result[r, c] = std::exp(scores[r, c] - max); // safe softmax
                sum += result[r, c];
            }

            for (size_t c = 0; c < scores.size(1); ++c)
                result[r, c] /= sum;
        }
        return result;
    }

} // namespace inferno::linalg
