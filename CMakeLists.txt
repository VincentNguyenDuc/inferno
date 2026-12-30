cmake_minimum_required(VERSION 3.25)
project(inferno CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(inferno src/nn.cpp src/ops.cpp src/trainer.cpp src/losses.cpp src/activations.cpp src/optimizers.cpp)
target_include_directories(inferno PUBLIC include)

add_executable(main src/main.cpp)
target_link_libraries(main PRIVATE inferno)