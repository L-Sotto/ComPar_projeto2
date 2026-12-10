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
        case 1:
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
