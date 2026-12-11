
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

// Version 1: one thread per element (map pattern), GPT-2 tanh approximation.
__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < N){
        constexpr float sqrt_2_over_pi = 0.7978845608028654f;

        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        out[i] = 0.5f * x *(1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
    }
}

//phase3 1 thread 4 elements 
__global__ static void gelu_forward_kernel_v2(float* out, const float* inp, int N){
    int i =(blockIdx.x * blockDim.x + threadIdx.x) * 4;

    constexpr float sqrt_2_over_pi = 0.7978845608028654f;

    if(i + 3 < N){
        const float4 x = reinterpret_cast<const float4*>(inp)[i / 4];

        float4 result;

        float values[4] = {x.x, x.y, x.z, x.w};
        float* output = &result.x;

        #pragma unroll
        for(int j = 0; j < 4; j++){
            float v = values[j];
            float cube = 0.044715f * v * v * v;
            output[j] = 0.5f * v *
                        (1.0f + tanhf(sqrt_2_over_pi * (v + cube)));
        }
        reinterpret_cast<float4*>(out)[i / 4] = result;
    }
    else if(i < N){
        for(int j = i; j < N; j++){
            float v = inp[j];
            float cube = 0.044715f * v * v * v;
            out[j] = 0.5f * v *
                     (1.0f + tanhf(sqrt_2_over_pi * (v + cube)));
        }
    }
}



void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    constexpr int block = 256; // TODO: test with other values
    

    switch (version) {
        case 1:{
            const int grid = (N + block - 1) / block;
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;
        }
        case 2:{
            const int grid = (N + block * 4 - 1) / (block * 4);
            gelu_forward_kernel_v2<<<grid, block>>>(d_out, d_inp, N);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
