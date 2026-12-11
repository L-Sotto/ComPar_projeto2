
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

static void gelue_test(const int version) {
    constexpr int N = (1 << 20) +3; // 1M elements; big enough that timing isn't launch-overhead-dominated
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_inp = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -3.0f, 3.0f);
    // CPU reference, also timed (average of cpu_reps runs) for the CPU vs GPU comparison
    constexpr int cpu_reps = 5;
    const auto cpu_t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < cpu_reps; r++)
        gelu_forward_cpu(h_ref, h_inp, N);
    const auto cpu_t1 = std::chrono::steady_clock::now();
    printf("CPU reference: %.4f ms (avg over %d)\n",
           std::chrono::duration<double, std::milli>(cpu_t1 - cpu_t0).count() / cpu_reps, cpu_reps);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp, N * sizeof(float), cudaMemcpyHostToDevice));

    gelu_forward(version, d_out, d_inp, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "gelu_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        gelu_forward(version, d_out, d_inp, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_inp); std::free(h_out); std::free(h_ref);
    cudaFree(d_inp); cudaFree(d_out);
}


TEST(Gelu, V1) {
    constexpr auto version = 1;
    gelue_test(version);
}

TEST(Gelu, V2){
    constexpr auto version = 2;
    gelue_test(version);
}
