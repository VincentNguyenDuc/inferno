#include <gtest/gtest.h>
#include <inferno/linalg.hpp>

#include <vector>

using namespace inferno;
using namespace inferno::linalg;

namespace {

    // The shapes must match too, or this doesn't compile.
    template <size_t... Dims>
    void expect_equal(const Tensor<Dims...>& actual, const Tensor<Dims...>& expected) {
        ASSERT_EQ(actual.shape(), expected.shape());
        for (size_t i = 0; i < actual.values().size(); ++i)
            EXPECT_NEAR(actual.values()[i], expected.values()[i], 1e-4f) << "at entry " << i;
    }

    template <typename A, typename B>
    concept CanMatmul = requires(A a, B b) { matmul(a, b); };

    // Shape mistakes are caught by the compiler.
    static_assert(CanMatmul<Tensor<2, 3>, Tensor<3, 4>>);
    static_assert(!CanMatmul<Tensor<2, 3>, Tensor<4, 3>>);
    static_assert(CanMatmul<Tensor<2, Dynamic>, Tensor<4, 3>>); // checked by an assert instead

} // namespace

TEST(Linalg, Dot) {
    // 1*4 + 2*5 + 3*6
    EXPECT_FLOAT_EQ(dot(Tensor<3>{1, 2, 3}.values(), Tensor<3>{4, 5, 6}.values()), 32);
}

TEST(Linalg, DotOfLongVectors) {
    // Long enough to use the SIMD loop, plus 3 leftover entries.
    EXPECT_FLOAT_EQ(dot(std::vector<float>(1003, 1.0f), std::vector<float>(1003, 2.0f)), 2006);
}

TEST(Linalg, Add) {
    expect_equal(add(Tensor<3>{1, 2, 3}, Tensor<3>{10, 20, 30}), Tensor<3>{11, 22, 33});
}

TEST(Linalg, Hadamard) {
    expect_equal(hadamard(Tensor<3>{1, 2, 3}, Tensor<3>{4, -5, 0}), Tensor<3>{4, -10, 0});
}

TEST(Linalg, Scale) { expect_equal(scale(Tensor<2, 2>{1, 2, 3, 4}, 2), Tensor<2, 2>{2, 4, 6, 8}); }

TEST(Linalg, Map) {
    expect_equal(map([](float x) { return x * x; }, Tensor<3>{1, -2, 3}), Tensor<3>{1, 4, 9});
}

TEST(Linalg, AddToRows) {
    expect_equal(
        add_to_rows(Tensor<2, 3>{1, 2, 3, 4, 5, 6}, Tensor<3>{10, 20, 30}),
        Tensor<2, 3>{11, 22, 33, 14, 25, 36}
    );
}

TEST(Linalg, SumRows) {
    expect_equal(sum_rows(Tensor<2, 3>{1, 2, 3, 4, 5, 6}), Tensor<3>{5, 7, 9});
}

TEST(Linalg, Transpose) {
    expect_equal(transpose(Tensor<2, 3>{1, 2, 3, 4, 5, 6}), Tensor<3, 2>{1, 4, 2, 5, 3, 6});
}

TEST(Linalg, Matmul) {
    expect_equal(
        matmul(Tensor<2, 3>{1, 2, 3, 4, 5, 6}, Tensor<3, 2>{1, 0, 0, 1, 1, 1}),
        Tensor<2, 2>{4, 5, 10, 11}
    );
}

TEST(Linalg, SoftmaxOfEachRow) {
    expect_equal(
        softmax(Tensor<2, 3>{1, 2, 3, 0, 0, 0}),
        Tensor<2, 3>{0.0900f, 0.2447f, 0.6652f, 0.3333f, 0.3333f, 0.3333f}
    );
}

TEST(Linalg, SoftmaxOfLargeScores) {
    expect_equal(softmax(Tensor<1, 2>{1000, 1000}), Tensor<1, 2>{0.5f, 0.5f});
}
