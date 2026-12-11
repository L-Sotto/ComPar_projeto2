// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include <cmath>

__global__ static void layernorm_forward_kernel(float* out, const float* inp,const float* weight, const float* bias,int rows, int C, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows){
        return;
    }

    __shared__ float partial[128];
    const float* row_in = inp + row * C;
    float* row_out = out + row * C;
    float local_sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        local_sum += row_in[c];
    }

    partial[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    float mean = partial[0] / C;
    __syncthreads(); // all threads must read partial[0] before it is overwritten below

    
    float local_var = 0.0f;

    for (int c = tid; c < C; c += blockDim.x) {
        float diff = row_in[c] - mean;
        local_var += diff * diff;
    }

    partial[tid] = local_var;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if(tid < stride){
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    float variance = partial[0] / C;
    float inv_std = rsqrtf(variance + eps);

    
    for(int c = tid; c < C; c += blockDim.x){
        float normalized = (row_in[c] - mean) * inv_std;
        row_out[c] = normalized * weight[c] + bias[c];
    }
}


__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return value;
}


//phase3 - wrap-level reductions allow multiple threads to cooperate in computing the mean and variance reduction
__global__ static void layernorm_forward_kernel_v2(float* out, const float* inp,const float* weight, const float* bias, int rows, int C, float eps){
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_id = tid / 32;

    if(row >= rows){ 
        return;
    }

    __shared__ float warp_partial[4];

    const float* row_in = inp + row * C;
    float* row_out = out + row * C;

    float local_sum = 0.0f;
    for(int c = tid; c < C; c += blockDim.x){
        local_sum += row_in[c];
    }
    
    local_sum = warp_reduce_sum(local_sum);

    if(lane == 0){
        warp_partial[warp_id] = local_sum;
    }
    __syncthreads();

    if(warp_id == 0){
        float value = (lane < 4) ? warp_partial[lane] : 0.0f;
        value = warp_reduce_sum(value);

        if(lane == 0){
            warp_partial[0] = value;
        }
           
    }

    __syncthreads();

    float mean = warp_partial[0] / C;
    __syncthreads();

    
    float local_var = 0.0f;
    for(int c = tid; c < C; c += blockDim.x){
        float diff = row_in[c] - mean;
        local_var += diff * diff;
    }
    local_var = warp_reduce_sum(local_var);

    if(lane == 0){
        warp_partial[warp_id] = local_var;
    }
        

    __syncthreads();

    if(warp_id == 0){
        float value = (lane < 4) ? warp_partial[lane] : 0.0f;
        value = warp_reduce_sum(value);

        if(lane == 0){
            warp_partial[0] = value;
        }
            
    }

    __syncthreads();
    float variance = warp_partial[0] / C;
    float inv_std = rsqrtf(variance + eps);

    for(int c = tid; c < C; c += blockDim.x){
        float normalized = (row_in[c] - mean) * inv_std;
        row_out[c] = normalized * weight[c] + bias[c];
    }
}


void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    
    switch (version) {
        case 1: {
            int block = 128;
            int grid = rows;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 2:{
            int block = 128;
            int grid = rows;
            layernorm_forward_kernel_v2<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

