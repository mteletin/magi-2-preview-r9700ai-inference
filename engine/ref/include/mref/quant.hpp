// Reference quantisers and error metrics. INT8 rowwise matches comfy_kitchen quantize_int8_rowwise:
// scale = max(absmax/127, 1e-30) (float32), q = clamp(round_half_even(x/scale), -128, 127).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace mref {

inline int8_t q8(float v) { float r = std::nearbyintf(v); return (int8_t)std::max(-128.f, std::min(127.f, r)); }

// x: [rows, K] float -> q [rows, K], scale [rows]
inline void quantize_int8_rows(const float* x, long rows, long K, int8_t* q, float* scale) {
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; ++r) {
    float am = 0; for (long k = 0; k < K; ++k) am = std::max(am, std::fabs(x[r * K + k]));
    float s = std::max(am / 127.0f, 1e-30f); scale[r] = s;
    for (long k = 0; k < K; ++k) q[r * K + k] = q8(x[r * K + k] / s); }
}
inline void dequantize_int8_rows(const int8_t* q, const float* scale, long rows, long K, float* out) {
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; ++r) for (long k = 0; k < K; ++k) out[r * K + k] = (float)q[r * K + k] * scale[r];
}

// Group-wise weight-only quantisation to `bits` (2..8) along K, symmetric (scale only) or asymmetric (scale+zero).
// Returns the dequantised values (fake-quant) so error can be measured; packing comes later.
inline void fakequant_groups(const float* w, long rows, long K, int g, int bits, bool asym, float* out) {
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; ++r) for (long k0 = 0; k0 < K; k0 += g) {
    long k1 = std::min<long>(K, k0 + g); float mn = w[r * K + k0], mx = mn;
    for (long k = k0; k < k1; ++k) { mn = std::min(mn, w[r * K + k]); mx = std::max(mx, w[r * K + k]); }
    if (asym) { int qmax = (1 << bits) - 1; float s = std::max((mx - mn) / qmax, 1e-30f), z = std::nearbyintf(-mn / s);
      for (long k = k0; k < k1; ++k) { float q = std::min<float>(qmax, std::max(0.f, std::nearbyintf(w[r * K + k] / s) + z)); out[r * K + k] = (q - z) * s; } }
    else { int qmax = (1 << (bits - 1)) - 1; float am = std::max(std::fabs(mn), std::fabs(mx)), s = std::max(am / qmax, 1e-30f);
      for (long k = k0; k < k1; ++k) { float q = std::min<float>(qmax, std::max<float>(-qmax - 1, std::nearbyintf(w[r * K + k] / s))); out[r * K + k] = q * s; } } }
}

struct Err { double rel = 0, maxabs = 0, cos = 0; };
inline Err compare(const float* a, const float* ref, long n) {  // a vs reference
  double dd = 0, rr = 0, ar = 0, aa = 0, mx = 0;
  for (long i = 0; i < n; ++i) { double d = (double)a[i] - ref[i]; dd += d * d; rr += (double)ref[i] * ref[i]; ar += (double)a[i] * ref[i]; aa += (double)a[i] * a[i]; mx = std::max(mx, std::fabs(d)); }
  Err e; e.rel = std::sqrt(dd / std::max(rr, 1e-300)); e.maxabs = mx; e.cos = ar / std::max(std::sqrt(aa * rr), 1e-300); return e;
}
}  // namespace mref
