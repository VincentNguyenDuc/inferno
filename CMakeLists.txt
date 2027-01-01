cmake_minimum_required(VERSION 3.25)
project(inferno CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Inferno
add_library(inferno src/linalg.cpp src/activations.cpp src/optimizers.cpp)
target_include_directories(inferno PUBLIC include)
target_compile_options(inferno PUBLIC -march=native)
set_source_files_properties(src/linalg.cpp PROPERTIES COMPILE_OPTIONS
    "-fassociative-math;-fno-signed-zeros;-fno-trapping-math;-fopt-info-vec")

# Tests
enable_testing()
find_package(GTest CONFIG REQUIRED)
add_executable(tests tests/tensor_test.cpp tests/linalg_test.cpp tests/nn_test.cpp)
target_link_libraries(tests PRIVATE inferno GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(tests)

# Perf
find_package(benchmark CONFIG REQUIRED)
add_executable(perf perf/perf.cpp)
target_link_libraries(perf PRIVATE inferno benchmark::benchmark_main)

# Examples
add_executable(xor examples/xor.cpp)
target_link_libraries(xor PRIVATE inferno)

add_executable(attention examples/attention.cpp)
target_link_libraries(attention PRIVATE inferno)
