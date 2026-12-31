#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <span>
#include <vector>

namespace inferno::linalg {

    class Vector {
    public:
        Vector() = default;
        explicit Vector(size_t size)
            : data_(size) {}
        Vector(std::initializer_list<float> values)
            : data_(values) {}

        size_t size() const { return data_.size(); }

        float& operator[](size_t i) { return data_[i]; }
        float operator[](size_t i) const { return data_[i]; }

        auto begin() { return data_.begin(); }
        auto end() { return data_.end(); }
        auto begin() const { return data_.begin(); }
        auto end() const { return data_.end(); }

    private:
        std::vector<float> data_;
    };

    class Matrix {
    public:
        Matrix(size_t rows, size_t cols);

        size_t rows() const { return rows_; }
        size_t cols() const { return cols_; }

        std::span<float> operator[](size_t j) { return data_[j]; }
        std::span<const float> operator[](size_t j) const { return data_[j]; }

    private:
        size_t rows_, cols_;
        std::vector<Vector> data_;
    };

    float dot(std::span<const float> a, std::span<const float> b);
    Vector add(const Vector& a, const Vector& b);
    Vector matvec(const Matrix& mat, const Vector& vec);
    Matrix transpose(const Matrix& mat);
    Matrix outer(const Vector& a, const Vector& b);
    Vector map(const std::function<float(float)>& f, const Vector& v);
    Vector hadamard(const Vector& a, const Vector& b);
    Vector softmax(std::span<const float> scores);
    Matrix matmul(const Matrix& A, const Matrix& B);

} // namespace inferno::linalg
