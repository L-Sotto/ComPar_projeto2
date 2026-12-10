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

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

// Version 1: one thread per query (b, h, t). Each thread does, for its own
// query, what the CPU reference does inside its three outer loops:
//   1) scores against keys 0..t (causal), scaled by 1/sqrt(HS)
//   2) softmax over those scores (max, exp + sum)
//   3) weighted sum of the values 0..t
__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T) return;

    // Split the global index into (b, h, t). t varies fastest, so the threads
    // of a warp share (b, h) and read the same key/value row at each step.
    int t = idx % T;
    int h = (idx / T) % NH;
    int b = idx / (T * NH);

    int C = NH * HS;
    float scale = 1.0f / sqrtf(static_cast<float>(HS));
    const float* qt = q + (b * T + t) * C + h * HS;

    // 1) scaled dot products with keys 0..t, keeping the maximum
    float scores[MAX_T];
    float maxv = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* kt2 = k + (b * T + t2) * C + h * HS;
        float dot = 0.0f;
        for (int s = 0; s < HS; s++) dot += qt[s] * kt2[s];
        dot *= scale;
        scores[t2] = dot;
        if (dot > maxv) maxv = dot;
    }

    // 2) softmax over the t+1 scores
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        float e = expf(scores[t2] - maxv);
        scores[t2] = e;
        sum += e;
    }
    for (int t2 = 0; t2 <= t; t2++) scores[t2] /= sum;

    // 3) weighted sum of the values; each output element is written once
    float* ot = out + (b * T + t) * C + h * HS;
    for (int s = 0; s < HS; s++) {
        float acc = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            acc += scores[t2] * v[(b * T + t2) * C + h * HS + s];
        }
        ot[s] = acc;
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
