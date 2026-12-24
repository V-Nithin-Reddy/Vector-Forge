cmake_minimum_required(VERSION 3.16)
project(VectorForge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VECTORFORGE_ENABLE_NATIVE "Optimize with -march=native for local CPU" OFF)

add_library(vectorforge_core
    src/metrics.cpp
    src/vector_storage.cpp
    src/brute_force_index.cpp
)

target_include_directories(vectorforge_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(vectorforge_core
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

if(VECTORFORGE_ENABLE_NATIVE)
    target_compile_options(vectorforge_core PRIVATE -march=native)
endif()

enable_testing()

add_executable(storage_and_brute_force_test tests/storage_and_brute_force_test.cpp)
target_link_libraries(storage_and_brute_force_test PRIVATE vectorforge_core)
target_compile_options(storage_and_brute_force_test PRIVATE -Wall -Wextra -Wpedantic)

add_test(NAME storage_and_brute_force_test COMMAND storage_and_brute_force_test)
