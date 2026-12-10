#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "common.h"
#include "ops.h"

// Max absolute and relative error between two arrays.
static void compare(const char* name, const float* ref, const float* got, size_t n,
                    float tol) {
  double max_abs = 0, max_rel = 0;
  for (size_t i = 0; i < n; i++) {
    double d = std::fabs((double)ref[i] - got[i]);
    double r = d / (std::fabs((double)ref[i]) + 1e-8);
    if (d > max_abs) max_abs = d;
    if (r > max_rel) max_rel = r;
  }
  printf("%-10s max_abs=%.3e max_rel=%.3e  %s\n", name, max_abs, max_rel,
         max_abs <= tol ? "PASS" : "FAIL");
}

// Time a GPU function with CUDA events (average over iters, after warmup).
template <typename F>
static float time_ms(F fn, int iters = 100) {
  for (int i = 0; i < 10; i++) fn();
  cudaEvent_t s, e;
  CUDA_CHECK(cudaEventCreate(&s));
  CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(s));
  for (int i = 0; i < iters; i++) fn();
  CUDA_CHECK(cudaEventRecord(e));
  CUDA_CHECK(cudaEventSynchronize(e));
  float ms;
  CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
  return ms / iters;
}

int main(int argc, char** argv) {
  // Default: B*T rows x 4C (FFN hidden size) = 8*128*1024
  size_t n = (argc > 1) ? strtoull(argv[1], nullptr, 10) : (size_t)8 * 128 * 1024;
  printf("n = %zu elements\n", n);

  std::vector<float> a(n), b(n), ref(n), got(n);
  srand(42);
  for (size_t i = 0; i < n; i++) {
    a[i] = 4.0f * rand() / RAND_MAX - 2.0f;
    b[i] = 4.0f * rand() / RAND_MAX - 2.0f;
  }

  float *d_a, *d_b, *d_out;
  CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_a, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  // GELU
  gelu_forward_cpu(ref.data(), a.data(), n);
  gelu_forward_gpu(d_out, d_a, n);
  CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
  compare("gelu", ref.data(), got.data(), n, 1e-5f);
  printf("  gelu     %.4f ms\n", time_ms([&] { gelu_forward_gpu(d_out, d_a, n); }));

  // Residual
  residual_forward_cpu(ref.data(), a.data(), b.data(), n);
  residual_forward_gpu(d_out, d_a, d_b, n);
  CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
  compare("residual", ref.data(), got.data(), n, 1e-6f);
  printf("  residual %.4f ms\n", time_ms([&] { residual_forward_gpu(d_out, d_a, d_b, n); }));

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_out);
  return 0;
}
