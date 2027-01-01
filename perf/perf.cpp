#include <benchmark/benchmark.h>
#include <inferno/inferno.hpp>

#include <span>
#include <vector>

static void fill_random(std::span<float> values) {
    for (float& x : values)
        x = inferno::random::getNormal(0.0f, 1.0f);
}

static void BM_Dot(benchmark::State& state) {
    std::vector<float> a(state.range(0)), b(state.range(0));
    fill_random(a);
    fill_random(b);
    for (auto _ : state)
        benchmark::DoNotOptimize(inferno::linalg::dot(a, b));
}
BENCHMARK(BM_Dot)->Arg(16)->Arg(256)->Arg(1024)->Arg(2048)->Arg(4096);

// The size is part of the type, so each size is its own benchmark.
template <size_t Size>
static void BM_LinearForward(benchmark::State& state) {
    inferno::Linear<Size, Size> layer(inferno::activations::relu);
    inferno::Tensor<1, Size> row;
    fill_random(row.values());
    const inferno::Tensor<inferno::Dynamic, Size> inputs = row;
    for (auto _ : state)
        benchmark::DoNotOptimize(layer.forward(inputs));
}
BENCHMARK(BM_LinearForward<16>);
BENCHMARK(BM_LinearForward<64>);
BENCHMARK(BM_LinearForward<256>);
BENCHMARK(BM_LinearForward<1024>);
