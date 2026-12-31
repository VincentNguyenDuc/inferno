#include <gtest/gtest.h>
#include <inferno/linalg.hpp>

#include <initializer_list>

using namespace inferno::linalg;

namespace {

    Matrix make_matrix(std::initializer_list<Vector> rows) {
        Matrix mat(rows.size(), rows.begin()->size());
        size_t r = 0;
        for (const auto& row : rows) {
            for (size_t c = 0; c < mat.cols(); ++c)
                mat[r][c] = row[c];
            ++r;
        }
        return mat;
    }

    void expect_equal(const Vector& actual, const Vector& expected) {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i)
            EXPECT_FLOAT_EQ(actual[i], expected[i]) << "at index " << i;
    }

    void expect_equal(const Matrix& actual, const Matrix& expected) {
        ASSERT_EQ(actual.rows(), expected.rows());
        ASSERT_EQ(actual.cols(), expected.cols());
        for (size_t r = 0; r < actual.rows(); ++r)
            for (size_t c = 0; c < actual.cols(); ++c)
                EXPECT_FLOAT_EQ(actual[r][c], expected[r][c]) << "at row " << r << ", col " << c;
    }

} // namespace

TEST(Linalg, Dot) {
    // 1*4 + 2*5 + 3*6
    EXPECT_FLOAT_EQ(dot(Vector{1, 2, 3}, Vector{4, 5, 6}), 32);
}

TEST(Linalg, DotOfLongVectors) {
    // Long enough to use the SIMD loop, plus 3 leftover entries.
    Vector a(1003), b(1003);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = 1;
        b[i] = 2;
    }
    EXPECT_FLOAT_EQ(dot(a, b), 2006);
}

TEST(Linalg, Softmax) {
    auto result = softmax(Vector{1, 2, 3});
    ASSERT_EQ(result.size(), 3);
    EXPECT_NEAR(result[0], 0.0900f, 1e-4f);
    EXPECT_NEAR(result[1], 0.2447f, 1e-4f);
    EXPECT_NEAR(result[2], 0.6652f, 1e-4f);
}

TEST(Linalg, SoftmaxOfLargeScores) {
    expect_equal(softmax(Vector{1000, 1000}), Vector{0.5f, 0.5f});
}

TEST(Linalg, Add) { expect_equal(add(Vector{1, 2, 3}, Vector{10, 20, 30}), Vector{11, 22, 33}); }

TEST(Linalg, Hadamard) {
    expect_equal(hadamard(Vector{1, 2, 3}, Vector{4, -5, 0}), Vector{4, -10, 0});
}

TEST(Linalg, Map) {
    expect_equal(map([](float x) { return x * x; }, Vector{1, -2, 3}), Vector{1, 4, 9});
}

TEST(Linalg, Matvec) {
    auto mat = make_matrix({{1, 2, 3}, {4, 5, 6}});
    // [1*1 + 2*0 + 3*(-1), 4*1 + 5*0 + 6*(-1)]
    expect_equal(matvec(mat, Vector{1, 0, -1}), Vector{-2, -2});
}

TEST(Linalg, Transpose) {
    auto mat = make_matrix({{1, 2, 3}, {4, 5, 6}});
    expect_equal(transpose(mat), make_matrix({{1, 4}, {2, 5}, {3, 6}}));
}

TEST(Linalg, Outer) {
    expect_equal(outer(Vector{1, -2}, Vector{1, 2, 3}), make_matrix({{1, 2, 3}, {-2, -4, -6}}));
}
