cmake_minimum_required(VERSION 3.18)

# Set the GPU architecture to match the cluster GPU (nvidia-smi / compute capability),
# e.g. cmake .. -DCMAKE_CUDA_ARCHITECTURES=75
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

project(compar2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include_directories(include)

add_library(ops STATIC
  src/cpu_ops.cpp
  src/gpu_elementwise.cu
)

add_executable(test_elementwise test/test_elementwise.cu)
target_link_libraries(test_elementwise ops)
