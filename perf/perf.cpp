#include <benchmark/benchmark.h>
#include <inferno/inferno.hpp>
#include <vector>

inferno::linalg::Vector random_vector(size_t size) {
    inferno::linalg::Vector v(size);
    for (auto& x : v)
        x = inferno::random::getNormal(0.0f, 1.0f);
    return v;
}

static void BM_Dot(benchmark::State& state) {
    auto a = random_vector(state.range(0));
    auto b = random_vector(state.range(0));
    for (auto _ : state)
        benchmark::DoNotOptimize(inferno::linalg::dot(a, b));
}
BENCHMARK(BM_Dot)->Arg(16)->Arg(256)->Arg(1024)->Arg(2048)->Arg(4096);

static void BM_LayerForward(benchmark::State& state) {
    size_t size = state.range(0);
    inferno::Layer layer(size, size, inferno::activations::relu);
    auto inputs = random_vector(size);
    for (auto _ : state)
        benchmark::DoNotOptimize(layer.forward(inputs));
}
BENCHMARK(BM_LayerForward)->RangeMultiplier(2)->Range(16, 1024);
