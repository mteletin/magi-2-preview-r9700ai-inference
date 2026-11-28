// ConvRot "regular" Hadamard: H = kron(H4,...,H4)/sqrt(n), n a power of 4. Symmetric and orthonormal, so H*H = I.
// Matches comfy_kitchen.tensor.int8_utils._build_hadamard. Applied per group of g along the last dimension.
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>
namespace mref {

inline bool is_pow4(int n) { if (n < 4) return false; while (n % 4 == 0) n /= 4; return n == 1; }

// In-place y = H x for one group of n floats (fast: log4(n) passes of the 4x4 butterfly).
inline void hadamard_group(float* x, int n) {
  for (int stride = 1; stride < n; stride *= 4)
    for (int base = 0; base < n; base += stride * 4)
      for (int i = 0; i < stride; ++i) {
        float* p = x + base + i;
        float a = p[0], b = p[stride], c = p[2 * stride], d = p[3 * stride];
        p[0] = a + b + c - d; p[stride] = a + b - c + d; p[2 * stride] = a - b + c + d; p[3 * stride] = -a + b + c + d; }
  const float s = 1.0f / std::sqrt((float)n);
  for (int i = 0; i < n; ++i) x[i] *= s;
}
// Rotate every group of `g` along the row of length K (K % g == 0), for `rows` rows.
inline void hadamard_rows(float* x, long rows, long K, int g) {
  if (!is_pow4(g)) throw std::runtime_error("group must be a power of 4");
  if (K % g) throw std::runtime_error("K not divisible by group");
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; ++r) for (long k = 0; k < K; k += g) hadamard_group(x + r * K + k, g);
}
// Explicit matrix (for tests only).
inline std::vector<float> hadamard_matrix(int n) {
  static const int h4[4][4] = {{1,1,1,-1},{1,1,-1,1},{1,-1,1,1},{-1,1,1,1}};
  std::vector<float> h(1, 1.0f); int cur = 1;
  while (cur < n) { std::vector<float> nh((size_t)cur * 4 * cur * 4);
    for (int i = 0; i < cur; ++i) for (int j = 0; j < cur; ++j) for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b)
      nh[(size_t)(i * 4 + a) * (cur * 4) + (j * 4 + b)] = h[(size_t)i * cur + j] * h4[a][b];
    h.swap(nh); cur *= 4; }
  float s = 1.0f / std::sqrt((float)n); for (auto& v : h) v *= s; return h;
}
}  // namespace mref
