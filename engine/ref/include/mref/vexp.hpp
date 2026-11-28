// AVX2 exp(x) for float, Cephes-style range reduction + degree-5 polynomial (rel err ~2e-7, same as expf class).
#pragma once
#include <immintrin.h>
namespace mref {
static inline __m256 exp256_ps(__m256 x) {
  const __m256 hi = _mm256_set1_ps(88.3762626647949f), lo = _mm256_set1_ps(-88.3762626647949f);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f));
  fx = _mm256_floor_ps(fx);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x); x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f)); y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f)); y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
  y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(e)); }
// in place: s[j] = exp(s[j]*scale - mx); returns sum (double)
static inline double exp_scale_sum(float* s, long n, float scale, float mx) {
  const __m256 vs = _mm256_set1_ps(scale), vm = _mm256_set1_ps(mx); __m256 acc = _mm256_setzero_ps(); long j = 0;
  for (; j + 8 <= n; j += 8) { __m256 v = exp256_ps(_mm256_fmsub_ps(_mm256_loadu_ps(s + j), vs, vm)); _mm256_storeu_ps(s + j, v); acc = _mm256_add_ps(acc, v); }
  alignas(32) float t[8]; _mm256_store_ps(t, acc); double sum = 0; for (int i = 0; i < 8; ++i) sum += t[i];
  for (; j < n; ++j) { s[j] = std::exp(s[j] * scale - mx); sum += s[j]; } return sum; }
static inline float max_scaled(const float* s, long n, float scale, float init) {
  __m256 m = _mm256_set1_ps(init * (1.0f / scale)); long j = 0; for (; j + 8 <= n; j += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(s + j));
  alignas(32) float t[8]; _mm256_store_ps(t, m); float r = t[0]; for (int i = 1; i < 8; ++i) r = std::max(r, t[i]); for (; j < n; ++j) r = std::max(r, s[j]); return r * scale; }
}  // namespace mref
