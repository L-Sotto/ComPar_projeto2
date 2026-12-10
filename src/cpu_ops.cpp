#include "ops.h"
#include <cmath>

// GPT-2 style GELU (tanh approximation).
// CHECK that this matches the official reference when you get it.
void gelu_forward_cpu(float* out, const float* in, size_t n) {
  const float k = std::sqrt(2.0f / std::acos(-1.0f));

  for (size_t i = 0; i < n; i++) {
    float x = in[i];
    float cube = 0.044715f * x * x * x;
    out[i] = 0.5f * x * (1.0f + std::tanh(k * (x + cube)));
  }
}

void residual_forward_cpu(float* out, const float* a, const float* b, size_t n) {
  for (size_t i = 0; i < n; i++){
    out[i] = a[i] + b[i];
  }
}
