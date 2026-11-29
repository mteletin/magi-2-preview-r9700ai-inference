// Native fp32 GEMM for Zen2 (AVX2 + FMA3), BLIS-style: C[M,N] (+)= A[M,K] * B[N,K]^T.
// B (weights) is pre-packed once into 16-column panels [ceil(N/16)][K][16]; A is packed per call into 6-row panels
// [ceil(M/6)][K][6]. Micro-kernel: 6x16 tile = 12 ymm accumulators, 6 broadcasts + 2 loads + 12 FMA per k.
// K is processed in KC blocks so the A and B micro-panels stay in L1/L2. fp32 accumulation (not double).
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>
namespace mref {
struct PackedB { long N = 0, K = 0; std::vector<float> p; long panels() const { return (N + 15) / 16; } };
inline PackedB pack_b(const float* B, long N, long K) {
  PackedB P; P.N = N; P.K = K; P.p.assign(P.panels() * K * 16, 0.0f);
#pragma omp parallel for schedule(static)
  for (long pn = 0; pn < P.panels(); ++pn) for (int j = 0; j < 16; ++j) { long n = pn * 16 + j; if (n >= N) break; const float* src = B + n * K; float* dst = P.p.data() + pn * K * 16 + j;
      for (long k = 0; k < K; ++k) dst[k * 16] = src[k]; }
  return P; }
// INT8 rows with per-row scale -> packed fp32 (dequantised in the stored, rotated basis). Single-threaded variant for
// per-expert use inside an outer parallel loop.
inline void pack_b_i8_into(const int8_t* q, const float* s, long N, long K, PackedB& P) {
  P.N = N; P.K = K; P.p.resize(P.panels() * K * 16);
  for (long pn = 0; pn < P.panels(); ++pn) { float* dst = P.p.data() + pn * K * 16;
    for (int j = 0; j < 16; ++j) { long n = pn * 16 + j; if (n >= N) { for (long k = 0; k < K; ++k) dst[k * 16 + j] = 0; continue; } const int8_t* src = q + n * K; const float sc = s[n];
      for (long k = 0; k < K; ++k) dst[k * 16 + j] = (float)src[k] * sc; } } }
inline PackedB pack_b_i8(const int8_t* q, const float* s, long N, long K) {
  PackedB P; P.N = N; P.K = K; P.p.assign(P.panels() * K * 16, 0.0f);
#pragma omp parallel for schedule(static)
  for (long pn = 0; pn < P.panels(); ++pn) for (int j = 0; j < 16; ++j) { long n = pn * 16 + j; if (n >= N) break; const int8_t* src = q + n * K; const float sc = s[n]; float* dst = P.p.data() + pn * K * 16 + j;
      for (long k = 0; k < K; ++k) dst[k * 16] = (float)src[k] * sc; }
  return P; }
namespace sg {
constexpr long KC = 512;
// 6x16 micro-kernel over kc steps. a: [kc][6], b: [kc][16] (stride 16), c rows at ldc. mr/nr: valid extents for the store.
static inline void ukernel(long kc, const float* a, const float* b, float* c, long ldc, int mr, int nr, bool acc) {
  __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
  for (long k = 0; k < kc; ++k) {
    const __m256 b0 = _mm256_loadu_ps(b + k * 16), b1 = _mm256_loadu_ps(b + k * 16 + 8); const float* ak = a + k * 6; __m256 av;
    av = _mm256_broadcast_ss(ak + 0); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
    av = _mm256_broadcast_ss(ak + 1); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
    av = _mm256_broadcast_ss(ak + 2); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
    av = _mm256_broadcast_ss(ak + 3); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
    av = _mm256_broadcast_ss(ak + 4); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
    av = _mm256_broadcast_ss(ak + 5); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51); }
  alignas(32) float t[6][16];
  _mm256_store_ps(t[0], c00); _mm256_store_ps(t[0] + 8, c01); _mm256_store_ps(t[1], c10); _mm256_store_ps(t[1] + 8, c11); _mm256_store_ps(t[2], c20); _mm256_store_ps(t[2] + 8, c21);
  _mm256_store_ps(t[3], c30); _mm256_store_ps(t[3] + 8, c31); _mm256_store_ps(t[4], c40); _mm256_store_ps(t[4] + 8, c41); _mm256_store_ps(t[5], c50); _mm256_store_ps(t[5] + 8, c51);
  for (int i = 0; i < mr; ++i) { float* cr = c + i * ldc; if (acc) for (int j = 0; j < nr; ++j) cr[j] += t[i][j]; else for (int j = 0; j < nr; ++j) cr[j] = t[i][j]; } }
// pack rows [m0, m0+6) of A, columns [k0, k0+kc) into ap[kc][6] (zero padded)
static inline void pack_a6(const float* A, long lda, long M, long m0, long k0, long kc, float* ap) {
  for (int i = 0; i < 6; ++i) { long m = m0 + i; if (m < M) { const float* src = A + m * lda + k0; for (long k = 0; k < kc; ++k) ap[k * 6 + i] = src[k]; } else for (long k = 0; k < kc; ++k) ap[k * 6 + i] = 0; } }
}  // namespace sg
// Single-threaded core (used per task). c must not alias a.
inline void sgemm_packed_st(const float* A, long lda, long M, const PackedB& B, float* C, long ldc, bool accumulate, std::vector<float>& abuf) {
  const long K = B.K; abuf.resize(sg::KC * 6 + 8);
  float* ap = (float*)(((uintptr_t)abuf.data() + 31) & ~(uintptr_t)31);
  for (long k0 = 0; k0 < K; k0 += sg::KC) { const long kc = std::min(sg::KC, K - k0); const bool acc = accumulate || k0 > 0;
    for (long m0 = 0; m0 < M; m0 += 6) { sg::pack_a6(A, lda, M, m0, k0, kc, ap); const int mr = (int)std::min<long>(6, M - m0);
      for (long pn = 0; pn < B.panels(); ++pn) { const int nr = (int)std::min<long>(16, B.N - pn * 16);
        sg::ukernel(kc, ap, B.p.data() + pn * K * 16 + k0 * 16, C + m0 * ldc + pn * 16, ldc, mr, nr, acc); } } } }
// Multi-threaded: one task per 96-row block; A packed once per k-block and reused across every column panel
// (tuned 2026-11-28: MB 48/96/192 -> 973/1081/1008 GFLOPS on 4096x9216x3072, results/sgemm_tune_cpu.txt).
inline void sgemm_packed(const float* A, long lda, long M, const PackedB& B, float* C, long ldc, bool accumulate = false) {
  // rows in 96-row blocks; when that gives too few tasks for the thread count, also split the column panels
  constexpr long MB = 96; const long K = B.K, mt = (M + MB - 1) / MB, np = B.panels();
  const long want = 4L * omp_get_max_threads(); const long cs = std::max(1L, std::min(np, (want + mt - 1) / mt)), pcs = (np + cs - 1) / cs;
#pragma omp parallel
  { static thread_local std::vector<float> abuf; if (abuf.size() < (size_t)(sg::KC * MB + 64)) abuf.resize(sg::KC * MB + 64);   // kept per thread across calls
    float* ap = (float*)(((uintptr_t)abuf.data() + 31) & ~(uintptr_t)31);
#pragma omp for collapse(2) schedule(dynamic, 1)
    for (long ti = 0; ti < mt; ++ti) for (long cj = 0; cj < cs; ++cj) { const long m0b = ti * MB, m1b = std::min(M, m0b + MB), p0 = cj * pcs, p1 = std::min(np, p0 + pcs);
      for (long k0 = 0; k0 < K; k0 += sg::KC) { const long kc = std::min(sg::KC, K - k0); const bool acc = accumulate || k0 > 0;
        for (long m0 = m0b; m0 < m1b; m0 += 6) sg::pack_a6(A, lda, M, m0, k0, kc, ap + (m0 - m0b) / 6 * kc * 6);
        for (long pn = p0; pn < p1; ++pn) { const int nr = (int)std::min<long>(16, B.N - pn * 16); const float* bp = B.p.data() + pn * K * 16 + k0 * 16;
          for (long m0 = m0b; m0 < m1b; m0 += 6) sg::ukernel(kc, ap + (m0 - m0b) / 6 * kc * 6, bp, C + m0 * ldc + pn * 16, ldc, (int)std::min<long>(6, M - m0), nr, acc); } } } } }
}  // namespace mref
