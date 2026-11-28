// Reference GEMMs. int8: C[m,n] (int32) = sum_k A[m,k]*W[n,k]  (exact; this is what iu8 WMMA computes).
#pragma once
#include <cstdint>
#include <vector>
#include "hadamard.hpp"
#include "quant.hpp"
namespace mref {

inline void gemm_i8_nt(const int8_t* A, const int8_t* W, long M, long N, long K, int32_t* C) {
#pragma omp parallel for collapse(2) schedule(static)
  for (long m = 0; m < M; ++m) for (long n = 0; n < N; ++n) {
    const int8_t* a = A + m * K; const int8_t* w = W + n * K; int32_t acc = 0;
    for (long k = 0; k < K; ++k) acc += (int32_t)a[k] * (int32_t)w[k];
    C[m * N + n] = acc; }
}
// float reference (double accumulate): C = X[M,K] * Wf[N,K]^T
inline void gemm_f32_nt(const float* X, const float* W, long M, long N, long K, float* C) {
#pragma omp parallel for collapse(2) schedule(static)
  for (long m = 0; m < M; ++m) for (long n = 0; n < N; ++n) {
    double acc = 0; const float* a = X + m * K; const float* w = W + n * K;
    for (long k = 0; k < K; ++k) acc += (double)a[k] * w[k];
    C[m * N + n] = (float)acc; }
}

// ConvRot INT8 linear (W8A8), as comfy_kitchen int8_linear(convrot=true): rotate x per group, quantise per row,
// int32 GEMM against stored (rotated) int8 weights, then scale by x_scale[m]*w_scale[n].
inline void convrot_linear_w8a8(const float* x, long M, long K, const int8_t* Wq, const float* wscale, long N, int group, float* y) {
  std::vector<float> xr(x, x + M * K); hadamard_rows(xr.data(), M, K, group);
  std::vector<int8_t> xq((size_t)M * K); std::vector<float> xs(M);
  quantize_int8_rows(xr.data(), M, K, xq.data(), xs.data());
  std::vector<int32_t> acc((size_t)M * N); gemm_i8_nt(xq.data(), Wq, M, N, K, acc.data());
#pragma omp parallel for collapse(2)
  for (long m = 0; m < M; ++m) for (long n = 0; n < N; ++n) y[m * N + n] = (float)acc[m * N + n] * xs[m] * wscale[n];
}
// Weight-only reference (activations stay float): y = rot(x) * (q*scale)^T. Equals the original-basis product since H is orthonormal.
inline void convrot_linear_w8a16(const float* x, long M, long K, const int8_t* Wq, const float* wscale, long N, int group, float* y) {
  std::vector<float> xr(x, x + M * K); hadamard_rows(xr.data(), M, K, group);
  std::vector<float> wd((size_t)N * K); dequantize_int8_rows(Wq, wscale, N, K, wd.data());
  gemm_f32_nt(xr.data(), wd.data(), M, N, K, y);
}
// Ground-truth in the ORIGINAL basis: W = H( q*scale ) per group, y = x W^T.
inline void convrot_linear_truth(const float* x, long M, long K, const int8_t* Wq, const float* wscale, long N, int group, float* y) {
  std::vector<float> wd((size_t)N * K); dequantize_int8_rows(Wq, wscale, N, K, wd.data()); hadamard_rows(wd.data(), N, K, group);
  gemm_f32_nt(x, wd.data(), M, N, K, y);
}
}  // namespace mref
