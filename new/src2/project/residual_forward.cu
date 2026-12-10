
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

// Version 1: one thread per element (map pattern).
__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    // Global thread index: block number * block size + position inside the block.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The grid is rounded up, so the last block may have extra threads.
    if (i < N) {
        out[i] = a[i] + b[i];
    }
}


void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
