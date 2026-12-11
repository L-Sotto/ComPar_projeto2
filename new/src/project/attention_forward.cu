// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include <cmath>
#include <cfloat>

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

// Version 1: one thread per query (b, h, t). Each thread does, for its own
// query, what the CPU reference does inside its three outer loops:
//   1) scores against keys 0..t (causal), scaled by 1/sqrt(HS)
//   2) softmax over those scores (max, exp + sum)
//   3) weighted sum of the values 0..t
__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * NH * T;

    if(idx >= total){
        return;
    } 


    int t = idx % T;
    int h = (idx / T) % NH;
    int b = idx / (T * NH);
    
    int q_offset = ((b * T + t) * NH + h) * HS;

    
    float scores[MAX_T];
    float scale = rsqrtf((float)HS);
    float max_score = -FLT_MAX;

    for(int j = 0; j <= t; j++){
        int k_offset = ((b * T + j) * NH + h) * HS;

        float score = 0.0f;

        for(int d = 0; d < HS; d++){
            score += q[q_offset + d] * k[k_offset + d];
        }

        score *= scale;
        scores[j] = score;

        max_score = fmaxf(max_score, score);
    }

    
    float sum = 0.0f;
    for(int j = 0; j <= t; j++){
        scores[j] = expf(scores[j] - max_score);
        sum += scores[j];
    }

    for(int j = 0; j <= t; j++){
        scores[j] /= sum;
    }

    int out_offset = ((b * T + t) * NH + h) * HS;

    for(int d = 0; d < HS; d++){
        float result = 0.0f;

        for (int j = 0; j <= t; j++) {
            int v_offset = ((b * T + j) * NH + h) * HS;

            result += scores[j] * v[v_offset + d];
        }

        out[out_offset + d] = result;

    }
}

#define TILE_K 16
#define QUERY_TILE 32
#define MAX_HS 64

//phase 3 - each block handles 32 queries for one batch element and head. Keys and values are stored in titles to be reused by all queries of the block
__global__ static void attention_forward_kernel_v2(float* out, const float* q, const float* k, const float* v, int B, int T, int NH, int HS){
    __shared__ float tile[TILE_K * MAX_HS];

    const int tid = threadIdx.x;
    const int blocks_per_head = (T + QUERY_TILE - 1) / QUERY_TILE;
    const int query_block = blockIdx.x % blocks_per_head;
    const int batch_head = blockIdx.x / blocks_per_head;
    const int b = batch_head / NH;
    const int h = batch_head % NH;
    const int t = query_block * QUERY_TILE + tid;
    const bool active = (t < T);
    float q_vec[MAX_HS];
    float scores[MAX_T];
    float acc[MAX_HS];
    const float scale = rsqrtf((float)HS);

    if(active){
        const int q_offset = ((b * T + t) * NH + h) * HS;
        for(int d = 0; d < HS; d++){
            q_vec[d] = q[q_offset + d];
            acc[d] = 0.0f;
        }
    }

    for(int key_start = 0; key_start < T; key_start += TILE_K){
        for(int i = tid; i < TILE_K * HS; i += blockDim.x){
            const int key_pos = key_start + i / HS;
            const int d = i % HS;

            if(key_pos < T){
                const int offset = ((b * T + key_pos) * NH + h) * HS;
                tile[i] = k[offset + d];
            } else{
                tile[i] = 0.0f;
            }
        }
        __syncthreads();

        if(active){
            int end = key_start + TILE_K;
            if(end > T){
                end = T;
            }
            if(end > t + 1){
                end = t + 1;
            }

            for(int j = key_start; j < end; j++){
                const int tile_row = j - key_start;
                float score = 0.0f;

                for(int d = 0; d < HS; d++){
                    score += q_vec[d] * tile[tile_row * HS + d];
                }
                score *= scale;
                scores[j] = score;
            }
        }
        __syncthreads();
    }

    if(active){
        float max_score = -FLT_MAX;

        for(int j = 0; j <= t; j++){
            max_score = fmaxf(max_score, scores[j]);
        }

        float sum = 0.0f;
        for(int j = 0; j <= t; j++){
            scores[j] = expf(scores[j] - max_score);
            sum += scores[j];
        }

        for(int j = 0; j <= t; j++){
            scores[j] /= sum;
        }
    }

    for(int key_start = 0; key_start < T; key_start += TILE_K){
        for(int i = tid; i < TILE_K * HS; i += blockDim.x){
            const int key_pos = key_start + i / HS;
            const int d = i % HS;
            if(key_pos < T){
                const int offset = ((b * T + key_pos) * NH + h) * HS;
                tile[i] = v[offset + d];
            } else{
                tile[i] = 0.0f;
            }
        }
        __syncthreads();

        if(active){
            int end = key_start + TILE_K;
            if(end > T){
                end = T;
            }
            if(end > t + 1){
                end = t + 1;
            }
            for(int j = key_start; j < end; j++){
                const int tile_row = j - key_start;
                const float weight = scores[j];
                for(int d = 0; d < HS; d++){
                    acc[d] += weight * tile[tile_row * HS + d];
                }
            }
        }
        __syncthreads();
    }

    if(active){
        const int out_offset = ((b * T + t) * NH + h) * HS;
        for(int d = 0; d < HS; d++){
            out[out_offset + d] = acc[d];
        }
    }
}


void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    
    
    const int total = B * NH * T;
    const int block = 128;  // TODO: test with other values
    int grid = (total + block - 1) / block;

    switch (version) {
        case 1:{
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        }
        case 2:{
            if(HS > MAX_HS){
                std::cerr << "attention_forward: HS exceeds MAX_HS=" << MAX_HS << std::endl;
                std::exit(1);
            }
        
            const int blocks_per_head = (T + QUERY_TILE - 1) / QUERY_TILE;
            const int grid_v2 = B * NH * blocks_per_head;
            attention_forward_kernel_v2<<<grid_v2, QUERY_TILE>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
        
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
