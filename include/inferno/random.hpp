#pragma once
#include <random>

namespace inferno::random {

    inline std::mt19937 engine{std::random_device{}()};

    inline int getInt(int min, int max) {
        std::uniform_int_distribution<int> dist(min, max);
        return dist(engine);
    }

    inline float getNormal(float mean, float stddev) {
        std::normal_distribution<float> dist(mean, stddev);
        return dist(engine);
    }
} // namespace inferno::random
