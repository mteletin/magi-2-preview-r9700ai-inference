// Emulation of comfy-kitchen's quantised weight formats (read from comfy_kitchen 4d0a996, backends/eager/w4a8_int8.py,
// convrot_w4a4.py, hip/w4a8_codec.h). Output = decoded weights (fake-quant) in the stored ConvRot basis.
// W{3,4,5,6}A8: per group g: level table (4b: fixed 16-LUT normalised to amax; 3b: 8-LUT; 5/6b: uniform ints -L..L),
//   ALS group-scale refinement (2 iters), row scale s_ch = rowmax|level*gs|/127, s_rel = e4m3(gs/s_ch),
//   5/6-bit: grid-aware search over s_rel and its two e4m3 neighbours; decoded int8 grid = clamp(round(level*s_rel),+-127);
//   each weight -> nearest grid value; weight = grid * s_ch.  (INT8 GEMM then runs on the grid values.)
// W4A4: weights int4 [-7,7] per group 64, scale absmax/7; activations int4 [-7,7] per ROW (whole K).
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
namespace mref {
inline const std::vector<float>& e4m3_table() {  // all positive finite e4m3fn values, ascending
  static std::vector<float> t = [] { std::vector<float> v; for (int b = 1; b <= 0x7E; ++b) { int e = (b >> 3) & 0xF, m = b & 7;
      v.push_back(e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.f + m / 8.f, e - 7)); } return v; }();
  return t; }
inline int e4m3_index(float x) {  // round-to-nearest (ties to even mantissa ~ ties to lower index here; negligible)
  auto& t = e4m3_table(); if (x <= t.front()) return 0; if (x >= t.back()) return (int)t.size() - 1;
  int i = (int)(std::upper_bound(t.begin(), t.end(), x) - t.begin()); float lo = t[i - 1], hi = t[i];
  return (x - lo < hi - x) ? i - 1 : (x - lo > hi - x ? i : ((i - 1) % 2 == 0 ? i - 1 : i)); }
inline const std::vector<float>& lut16() { static std::vector<float> v = {-0.980602f, -0.794529f, -0.638165f, -0.500986f, -0.377321f, -0.263187f, -0.155210f, -0.050720f, 0.052541f, 0.156985f, 0.265284f, 0.379533f, 0.502636f, 0.638953f, 0.794876f, 0.980671f}; return v; }
inline const std::vector<float>& lut8() { static std::vector<float> v = {-0.923975f, -0.594572f, -0.336347f, -0.109145f, 0.109145f, 0.336347f, 0.594572f, 0.923975f}; return v; }
inline int nearest_sorted(const float* lv, int L, float u) { int lo = 0, hi = L - 1; while (hi - lo > 1) { int m = (lo + hi) / 2; if (lv[m] <= u) lo = m; else hi = m; } return std::fabs(lv[lo] - u) <= std::fabs(lv[hi] - u) ? lo : hi; }

inline void kitchen_wxa8(const float* W, long N, long K, int g, int bits, float* out) {
  std::vector<float> table; bool uniform = bits >= 5;
  if (bits == 4) table = lut16(); else if (bits == 3) table = lut8(); else { int L = bits == 6 ? 31 : 15; for (int i = -L; i <= L; ++i) table.push_back((float)i); }
  const int NL = (int)table.size(); const long G = K / g;
#pragma omp parallel for schedule(dynamic, 16)
  for (long n = 0; n < N; ++n) {
    const float* w = W + n * K; std::vector<float> gs(G); std::vector<int> idx(K);
    for (long q = 0; q < G; ++q) { float am = 0; for (int i = 0; i < g; ++i) am = std::max(am, std::fabs(w[q * g + i]));
      gs[q] = std::max(uniform ? am / table.back() : am, 1e-8f);
      for (int it = 0; it <= 2; ++it) {  // assign, then 2 ALS refinements (+ final assign)
        for (int i = 0; i < g; ++i) idx[q * g + i] = nearest_sorted(table.data(), NL, w[q * g + i] / gs[q]);
        if (it == 2) break; double wl = 0, ll = 0; for (int i = 0; i < g; ++i) { float l = table[idx[q * g + i]]; wl += (double)w[q * g + i] * l; ll += (double)l * l; }
        gs[q] = (float)std::max(wl / std::max(ll, 1e-8), 1e-8); } }
    float smax = 0; for (long q = 0; q < G; ++q) for (int i = 0; i < g; ++i) smax = std::max(smax, std::fabs(table[idx[q * g + i]] * gs[q]));
    const float sch = std::max(smax / 127.f, 1e-8f); auto& et = e4m3_table();
    for (long q = 0; q < G; ++q) {
      int ei = e4m3_index(gs[q] / sch); int cands[3] = {ei, std::max(0, ei - 1), std::min((int)et.size() - 1, ei + 1)}; int nc = uniform ? 3 : 1;
      double best = 1e300; std::vector<float> bestv(g);
      for (int c = 0; c < nc; ++c) { float srel = et[cands[c]]; std::vector<float> grid(NL); for (int l = 0; l < NL; ++l) grid[l] = std::min(127.f, std::max(-127.f, std::nearbyintf(table[l] * srel)));
        std::vector<float> sg = grid; std::sort(sg.begin(), sg.end()); sg.erase(std::unique(sg.begin(), sg.end()), sg.end());
        double e = 0; std::vector<float> v(g); for (int i = 0; i < g; ++i) { float t = w[q * g + i] / sch; float d = sg[nearest_sorted(sg.data(), (int)sg.size(), t)]; v[i] = d * sch; e += (double)(v[i] - w[q * g + i]) * (v[i] - w[q * g + i]); }
        if (e < best) { best = e; bestv = v; } }
      for (int i = 0; i < g; ++i) out[n * K + q * g + i] = bestv[i]; } }
}
inline void int4_sym_groups(const float* x, long rows, long K, int g, float* out) {  // [-7,7], absmax/7 (W4A4 weights g=64; activations g=K)
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; ++r) for (long k0 = 0; k0 < K; k0 += g) { float am = 1e-10f; for (long k = k0; k < k0 + g; ++k) am = std::max(am, std::fabs(x[r * K + k]));
    float s = am / 7.f; for (long k = k0; k < k0 + g; ++k) out[r * K + k] = std::min(7.f, std::max(-7.f, std::nearbyintf(x[r * K + k] / s))) * s; }
}
}  // namespace mref
