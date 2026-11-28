// Native AVX2 INT8 GEMM (exact int32 accumulation), C[m,n] = sum_k A[m,k]*W[n,k]. Target: Zen2 (no VNNI, no AVX512).
// Exactness: operands widened to int16 and combined with vpmaddwd (int16*int16 pairs summed into int32): no saturation.
// Blocking: 2 rows of A x 4 rows of W per micro-kernel, K stepped by 16; W is the "B" operand stored [N,K] (K contiguous).
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <vector>
namespace mref {
namespace detail {
static inline int32_t hsum(__m256i v) { __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E)); a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)); return _mm_cvtsi128_si32(a); }
static inline __m256i ld16(const int8_t* p) { return _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)p)); }
}  // namespace detail
inline void gemm_i8_nt_avx2(const int8_t* A, const int8_t* W, long M, long N, long K, int32_t* C) {
  const long K16 = K & ~15L;
  constexpr long BN = 64;  // W panel (BN rows x K) reused across all M rows: keeps it cache-resident
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (long n0 = 0; n0 < N; n0 += BN) for (long m0 = 0; m0 < M; m0 += 32) {
    const long n1 = std::min(N, n0 + BN), m1 = std::min(M, m0 + 32);
    for (long m = m0; m < m1; m += 2) { const bool two = m + 1 < m1; const int8_t* a0 = A + m * K; const int8_t* a1 = two ? a0 + K : a0;
      long n = n0;
      for (; n + 4 <= n1; n += 4) { const int8_t* w0 = W + n * K; const int8_t* w1 = w0 + K; const int8_t* w2 = w1 + K; const int8_t* w3 = w2 + K;
        __m256i c00 = _mm256_setzero_si256(), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
        for (long k = 0; k < K16; k += 16) { __m256i x0 = detail::ld16(a0 + k), x1 = detail::ld16(a1 + k);
          __m256i y0 = detail::ld16(w0 + k), y1 = detail::ld16(w1 + k), y2 = detail::ld16(w2 + k), y3 = detail::ld16(w3 + k);
          c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(x0, y0)); c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(x0, y1));
          c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(x0, y2)); c03 = _mm256_add_epi32(c03, _mm256_madd_epi16(x0, y3));
          c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(x1, y0)); c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(x1, y1));
          c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(x1, y2)); c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(x1, y3)); }
        int32_t r0[4] = {detail::hsum(c00), detail::hsum(c01), detail::hsum(c02), detail::hsum(c03)}, r1[4] = {detail::hsum(c10), detail::hsum(c11), detail::hsum(c12), detail::hsum(c13)};
        for (long k = K16; k < K; ++k) for (int j = 0; j < 4; ++j) { r0[j] += (int32_t)a0[k] * W[(n + j) * K + k]; r1[j] += (int32_t)a1[k] * W[(n + j) * K + k]; }
        for (int j = 0; j < 4; ++j) { C[m * N + n + j] = r0[j]; if (two) C[(m + 1) * N + n + j] = r1[j]; } }
      for (; n < n1; ++n) { for (int r = 0; r < (two ? 2 : 1); ++r) { const int8_t* a = A + (m + r) * K; int32_t acc = 0; for (long k = 0; k < K; ++k) acc += (int32_t)a[k] * W[n * K + k]; C[(m + r) * N + n] = acc; } } } }
}
}  // namespace mref
