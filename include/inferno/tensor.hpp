#pragma once

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <mdspan>
#include <span>
#include <type_traits>
#include <vector>

namespace inferno {

    // A size that is only known when the program runs, e.g. the number of tokens.
    inline constexpr size_t Dynamic = std::dynamic_extent;

    // Tensor<3>           vector of 3
    // Tensor<2, 3>        matrix, 2 rows and 3 columns
    // Tensor<Dynamic, 3>  matrix, any number of rows and 3 columns
    // Tensor<2, 3, 4>     3 dimensions, and so on
    template <size_t... Dims>
    class Tensor {
    public:
        using Shape = std::extents<size_t, Dims...>; // stores only the dynamic sizes

        static constexpr size_t rank = sizeof...(Dims);
        static constexpr bool is_fixed = ((Dims != Dynamic) && ...);

        // Zeros: Tensor<2, 3> m;
        Tensor()
            requires(is_fixed)
            : Tensor(Shape{}) {}

        // Zeros, with the dynamic sizes given: Tensor<Dynamic, 3> m(Shape(5));
        explicit Tensor(Shape shape)
            : shape_(shape) {
            size_t count = 1;
            for (size_t d = 0; d < rank; ++d)
                count *= shape_.extent(d);
            data_.resize(count);
        }

        // Values, row by row: Tensor<2, 3> m{1, 2, 3, 4, 5, 6};
        Tensor(std::initializer_list<float> values)
            requires(is_fixed)
            : data_(values) {
            assert(values.size() == (Dims * ... * 1));
        }

        // A fixed size can become dynamic: Tensor<5, 3> -> Tensor<Dynamic, 3>
        template <size_t... Other>
            requires(sizeof...(Other) == sizeof...(Dims) &&
                     std::is_convertible_v<std::extents<size_t, Other...>, Shape>)
        Tensor(const Tensor<Other...>& other)
            : shape_(other.shape())
            , data_(other.values().begin(), other.values().end()) {}

        const Shape& shape() const { return shape_; }
        size_t size(size_t dim) const { return shape_.extent(dim); }

        // All entries in one line, whatever the shape.
        std::span<float> values() { return data_; }
        std::span<const float> values() const { return data_; }

        // One index per dimension: v[i], m[r, c], t[a, b, c]
        template <std::convertible_to<size_t>... Index>
            requires(sizeof...(Index) == sizeof...(Dims))
        float& operator[](Index... index) {
            return data_[position(index...)];
        }

        template <std::convertible_to<size_t>... Index>
            requires(sizeof...(Index) == sizeof...(Dims))
        float operator[](Index... index) const {
            return data_[position(index...)];
        }

    private:
        // Support for arbitrary shapes
        size_t position(std::convertible_to<size_t> auto... index) const {
            size_t result = 0;
            size_t d = 0;
            template for (const size_t i : {static_cast<size_t>(index)...}) {
                assert(i < size(d));
                result = result * size(d) + i;
                ++d;
            }
            return result;
        }

        Shape shape_;
        std::vector<float> data_; // one flat block
    };

    // Can these two sizes be equal? If one is dynamic, only an assert can tell.
    constexpr bool compatible(size_t a, size_t b) { return a == b || a == Dynamic || b == Dynamic; }

    template <typename T>
    inline constexpr bool is_tensor = false; // most types aren't tensors

    template <size_t... Dims>
    inline constexpr bool is_tensor<Tensor<Dims...>> = true; // these are

    template <typename T>
    concept AnyTensor = is_tensor<T>;

} // namespace inferno
