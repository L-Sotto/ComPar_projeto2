#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(err__));                                       \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

// Call right after a kernel launch.
#define CUDA_CHECK_LAUNCH()                                                     \
  do {                                                                          \
    CUDA_CHECK(cudaGetLastError());                                             \
    CUDA_CHECK(cudaDeviceSynchronize());                                        \
  } while (0)
