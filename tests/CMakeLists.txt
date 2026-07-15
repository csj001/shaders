# Unit tests for the portable, dependency-free C++ logic in this repository.
#
# The bulk of the samples require the proprietary Circle compiler plus
# Vulkan/OpenGL, CUDA, or Windows/DirectX and cannot be built or unit tested
# with a stock toolchain. The modules exercised here are pure, standard C++ and
# build with any C++17 compiler:
#   * shadertoy/adam7.hxx  - Adam7 interlacing traversal
#   * nbody/tipsy.h        - tipsy binary particle-file reader
#
# Build & run:
#   cmake -S tests -B build/tests
#   cmake --build build/tests
#   ctest --test-dir build/tests --output-on-failure
cmake_minimum_required(VERSION 3.14)
project(shaders_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

add_executable(unit_tests
  main.cxx
  test_adam7.cxx
  test_tipsy.cxx
)

if(MSVC)
  target_compile_options(unit_tests PRIVATE /W4)
else()
  target_compile_options(unit_tests PRIVATE -Wall -Wextra)
endif()

add_test(NAME unit_tests COMMAND unit_tests)
