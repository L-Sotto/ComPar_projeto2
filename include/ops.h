#pragma once
#include <cstddef>

// ---- CPU reference (replace with the official reference when you get it) ----
void gelu_forward_cpu(float* out, const float* in, size_t n);
void residual_forward_cpu(float* out, const float* a, const float* b, size_t n);

// ---- CUDA versions: take DEVICE pointers ----
void gelu_forward_gpu(float* d_out, const float* d_in, size_t n);
void residual_forward_gpu(float* d_out, const float* d_a, const float* d_b, size_t n);
