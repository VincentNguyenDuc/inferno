cmake_minimum_required(VERSION 3.20)
project(inferno CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(inferno src/neural_networks.cpp src/ops.cpp)
target_include_directories(inferno PUBLIC include)

add_executable(main src/main.cpp)
target_link_libraries(main PRIVATE inferno)