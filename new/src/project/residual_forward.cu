
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

// Version 1: one thread per element (map pattern).
__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < N){

        out[i] = a[i] + b[i];
    }
}

//phase3 1 thread processes 4 elements
__global__ static void residual_forward_kernel_v2(float* out, const float* a, const float* b, int N){
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;

    if(i + 3 < N){
        const float4 va = reinterpret_cast<const float4*>(a)[i / 4];
        const float4 vb = reinterpret_cast<const float4*>(b)[i / 4];
        float4 result;
        result.x = va.x + vb.x;
        result.y = va.y + vb.y;
        result.z = va.z + vb.z;
        result.w = va.w + vb.w;

        reinterpret_cast<float4*>(out)[i / 4] = result;
    }
    else if(i < N){
        for(int j = i; j < N; j++){
            out[j] = a[j] + b[j];
        }
    }
}


void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    constexpr int block = 256; // TODO: test with other values
    

    switch (version) {
        case 1:{
            const int grid = (N + block - 1) / block;
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;
        }
        case 2:{
            const int grid = (N + block * 4 - 1) / (block * 4);
            residual_forward_kernel_v2<<<grid, block>>>(d_out, d_a, d_b, N);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
