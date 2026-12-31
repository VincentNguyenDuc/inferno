#include <inferno/linalg.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>

namespace inferno::linalg {

    Matrix::Matrix(size_t rows, size_t cols)
        : rows_(rows)
        , cols_(cols)
        , data_(rows, Vector(cols)) {}

    float dot(std::span<const float> a, std::span<const float> b) {
        assert(a.size() == b.size());
        float sum = 0.0f;
        for (size_t i = 0; i < a.size(); ++i)
            sum += a[i] * b[i];
        return sum;
    }

    Vector add(const Vector& a, const Vector& b) {
        assert(a.size() == b.size());
        Vector result(a.size());
        for (size_t i = 0; i < a.size(); ++i)
            result[i] = a[i] + b[i];
        return result;
    }

    Vector matvec(const Matrix& mat, const Vector& vec) {
        assert(vec.size() == mat.cols());
        Vector result(mat.rows());
        for (size_t r = 0; r < mat.rows(); ++r)
            result[r] = dot(mat[r], vec);
        return result;
    }

    Matrix transpose(const Matrix& mat) {
        Matrix result(mat.cols(), mat.rows());
        for (size_t r = 0; r < mat.rows(); ++r)
            for (size_t c = 0; c < mat.cols(); ++c)
                result[c][r] = mat[r][c];
        return result;
    }

    Matrix outer(const Vector& a, const Vector& b) {
        Matrix result(a.size(), b.size());
        for (size_t r = 0; r < a.size(); ++r)
            for (size_t c = 0; c < b.size(); ++c)
                result[r][c] = a[r] * b[c];
        return result;
    }

    Vector map(const std::function<float(float)>& f, const Vector& v) {
        Vector result(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            result[i] = f(v[i]);
        return result;
    }

    Vector hadamard(const Vector& a, const Vector& b) {
        assert(a.size() == b.size());
        Vector result(a.size());
        for (size_t i = 0; i < a.size(); ++i)
            result[i] = a[i] * b[i];
        return result;
    }

    Vector softmax(std::span<const float> scores) {
        assert(!scores.empty());
        float max = std::ranges::max(scores);
        linalg::Vector result(scores.size());
        float sum = 0.0f;
        for (size_t i = 0; i < scores.size(); ++i) {
            result[i] = std::exp(scores[i] - max); // safe softmax
            sum += result[i];
        }

        for (float& r : result)
            r /= sum;

        return result;
    }

    Matrix matmul(const Matrix& a, const Matrix& b) {
        assert(a.cols() == b.rows());
        Matrix result(a.rows(), b.cols()); // starts at 0

        // Loop interchange
        for (size_t r = 0; r < a.rows(); ++r)
            for (size_t k = 0; k < a.cols(); ++k)
                for (size_t c = 0; c < b.cols(); ++c)
                    result[r][c] += a[r][k] * b[k][c];

        return result;
    }

} // namespace inferno::linalg
