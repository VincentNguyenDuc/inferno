#include <gtest/gtest.h>
#include <inferno/tensor.hpp>

#include <type_traits>

using namespace inferno;

// ---- Checked by the compiler: if one of these is wrong, the file doesn't build ----

static_assert(Tensor<3>::rank == 1);
static_assert(Tensor<2, 3>::rank == 2);
static_assert(Tensor<2, 3>::is_fixed);
static_assert(!Tensor<Dynamic, 3>::is_fixed);

// A tensor with a dynamic size can't be created without giving that size.
static_assert(std::is_default_constructible_v<Tensor<2, 3>>);
static_assert(!std::is_default_constructible_v<Tensor<Dynamic, 3>>);

// Fixed to dynamic is allowed. The other way isn't, and neither is a wrong size.
static_assert(std::is_convertible_v<Tensor<2, 3>, Tensor<Dynamic, 3>>);
static_assert(!std::is_convertible_v<Tensor<Dynamic, 3>, Tensor<2, 3>>);
static_assert(!std::is_convertible_v<Tensor<2, 4>, Tensor<Dynamic, 3>>);

// A shape doesn't silently turn into a tensor (explicit).
static_assert(!std::is_convertible_v<Tensor<2, 3>::Shape, Tensor<2, 3>>);

// [] takes exactly one index per dimension.
template <typename T>
concept HasTwoIndices = requires(T t) { t[0, 0]; };
static_assert(HasTwoIndices<Tensor<2, 3>>);
static_assert(!HasTwoIndices<Tensor<3>>);
static_assert(!HasTwoIndices<Tensor<2, 3, 4>>);

// Two sizes are compatible if they are equal, or if one is dynamic.
static_assert(compatible(3, 3));
static_assert(!compatible(3, 4));
static_assert(compatible(3, Dynamic));

// ---- Checked when the tests run ----

TEST(Tensor, StartsAtZero) {
    const Tensor<2, 3> mat;
    EXPECT_EQ(mat.values().size(), 6u);
    for (float x : mat.values())
        EXPECT_FLOAT_EQ(x, 0);
}

TEST(Tensor, VectorIndex) {
    const Tensor<3> vec{1, 2, 3};
    EXPECT_EQ(vec.size(0), 3u);
    EXPECT_FLOAT_EQ(vec[0], 1);
    EXPECT_FLOAT_EQ(vec[2], 3);
}

TEST(Tensor, MatrixIndex) {
    // [1 2 3]
    // [4 5 6]
    const Tensor<2, 3> mat{1, 2, 3, 4, 5, 6};
    EXPECT_EQ(mat.size(0), 2u); // rows
    EXPECT_EQ(mat.size(1), 3u); // columns
    EXPECT_FLOAT_EQ((mat[0, 2]), 3);
    EXPECT_FLOAT_EQ((mat[1, 0]), 4);
    EXPECT_FLOAT_EQ((mat[1, 2]), 6);
}

TEST(Tensor, WriteThroughIndex) {
    Tensor<2, 3> mat;
    mat[1, 0] = 7;
    EXPECT_FLOAT_EQ(mat.values()[3], 7); // 1 * 3 + 0
}

TEST(Tensor, FourDimensions) {
    Tensor<2, 3, 4, 5> t;
    EXPECT_EQ(t.values().size(), 120u);
    t[1, 2, 3, 4] = 7; // the last entry
    t[1, 0, 2, 1] = 5; // ((1 * 3 + 0) * 4 + 2) * 5 + 1 = 71
    EXPECT_FLOAT_EQ(t.values()[119], 7);
    EXPECT_FLOAT_EQ(t.values()[71], 5);
}

TEST(Tensor, DynamicRows) {
    using Rows = Tensor<Dynamic, 3>;
    Rows mat(Rows::Shape(5)); // 5 rows, known only now
    EXPECT_EQ(mat.size(0), 5u);
    EXPECT_EQ(mat.size(1), 3u);
    EXPECT_EQ(mat.values().size(), 15u);
    mat[4, 2] = 7;
    EXPECT_FLOAT_EQ(mat.values()[14], 7);
}

TEST(Tensor, FixedToDynamicKeepsValues) {
    const Tensor<Dynamic, 3> mat = Tensor<2, 3>{1, 2, 3, 4, 5, 6};
    EXPECT_EQ(mat.size(0), 2u);
    EXPECT_FLOAT_EQ((mat[1, 2]), 6);
}

TEST(Tensor, CopyIsIndependent) {
    const Tensor<2> original{1, 2};
    Tensor<2> copy = original;
    copy[0] = 9;
    EXPECT_FLOAT_EQ(original[0], 1);
}

TEST(TensorDeathTest, IndexOutOfRange) {
    // Column 3 doesn't exist, but position 3 does, so only the assert can notice.
    // In a release build there is no assert, and this only checks that it runs.
    Tensor<2, 3> mat;
    EXPECT_DEBUG_DEATH((mat[0, 3] = 1), "");
}
