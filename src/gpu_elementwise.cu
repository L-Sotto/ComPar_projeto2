#include "ops.h"
#include "common.h"

__global__ void gelu_kernel(float* out, const float* in, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float x = in[i];
    float cube = 0.044715f * x * x * x;
    out[i] = 0.5f * x * (1.0f + tanhf(k * (x + cube)));
  }
}

__global__ void residual_kernel(float* out, const float* a, const float* b, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

static const int BLOCK = 256;

void gelu_forward_gpu(float* d_out, const float* d_in, size_t n) {
  int grid = (int)((n + BLOCK - 1) / BLOCK);
  gelu_kernel<<<grid, BLOCK>>>(d_out, d_in, n);
  CUDA_CHECK(cudaGetLastError());
}

void residual_forward_gpu(float* d_out, const float* d_a, const float* d_b, size_t n) {
  int grid = (int)((n + BLOCK - 1) / BLOCK);
  residual_kernel<<<grid, BLOCK>>>(d_out, d_a, d_b, n);
  CUDA_CHECK(cudaGetLastError());
}
