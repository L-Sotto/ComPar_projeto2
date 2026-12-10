// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include <cfloat>

__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) return;

    __shared__ float partial[128];

    const float* row_in = inp + row * C;
    float* row_out = out + row * C;
    float local_max = -FLT_MAX;

    for(int c = tid; c < C; c += blockDim.x){
        local_max = fmaxf(local_max, row_in[c]);
    }

    partial[tid] = local_max;
    __syncthreads();

    for(int stride = blockDim.x / 2; stride > 0; stride /= 2){
        if (tid < stride) {
            partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
        }
        __syncthreads();
    }

    float row_max = partial[0];
    float local_sum = 0.0f;

    for(int c = tid; c < C; c += blockDim.x){
        local_sum += expf(row_in[c] - row_max);
    }

    partial[tid] = local_sum;
    __syncthreads();

    for(int stride = blockDim.x / 2; stride > 0; stride /= 2){
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    float row_sum = partial[0];
    for(int c = tid; c < C; c += blockDim.x){
        row_out[c] = expf(row_in[c] - row_max) / row_sum;
    }
}

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = rows;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
