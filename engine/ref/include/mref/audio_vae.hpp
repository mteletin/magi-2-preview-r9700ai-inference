// MAGI-2 audio decode on the CPU in fp32: the Stable Audio Open VAE decoder ("Oobleck") and the pipeline's time stretch.
// Semantics from the fork comfy/ldm/audio/autoencoder.py and comfy/ldm/magi2/latents.py @ b7e50fb; weights are read straight from
// stable-audio-open-1.0.safetensors (pretransform.model.decoder.*, 182 fp32 tensors, weight-normalised: weight = v * g / |v| with
// the norm taken per index of dimension 0, which is the OUTPUT channel of a convolution and the INPUT channel of a transposed one).
//   latent [64][L] (25 per second) -> conv 64->2048 (k 7) -> 5 blocks -> Snake -> conv 128->2 (k 7, no bias) -> [L * 2048][2]
//   block(in, out, stride s): Snake(in) -> transposed conv (k 2s, stride s, padding s/2) -> 3 residual units (dilation 1, 3, 9)
//       channels 2048->1024->512->256->128->128, strides 8, 8, 4, 4, 2
//   residual unit: x + conv1(Snake(conv7_dilated(Snake(x))))
//   Snake: x + sin(x * exp(alpha))^2 / (exp(beta) + 1e-9), alpha and beta per channel
//   time stretch: the model's audio is laid out at 51.2 kHz (2048 samples per latent); the clip plays at 44.1 kHz, so the decoded
//       wave is resampled to 441/512 of its length with the Fourier method (scipy.signal.resample): mref/resample.hpp
// The reference decodes with fp32 weights in fp32, so this is fp32 too (audio is the priority of the project: no reduced precision).
// Tensors are time-major [T][C] with zero rows before and after, so every convolution tap is one GEMM on a shifted row window.
#pragma once
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include "magi2.hpp"
#include "bufpool.hpp"
#include "sgemm_avx2.hpp"

namespace mref::avae {
constexpr long PADR = 28;   // zero rows on each side (the widest reach is 3 * 9 = 27 rows)
constexpr int ZC = 64, HOP = 2048;
struct Seq { long T = 0, C = 0; float* p = nullptr; Seq() {}
  Seq(long t, long c) : T(t), C(c) { p = (float*)bufpool().get((size_t)(t + 2 * PADR) * c * 4); memset(p, 0, (size_t)PADR * c * 4); memset(p + (size_t)(t + PADR) * c, 0, (size_t)PADR * c * 4); }   // only the margins are zeroed; the block may be a reused one (bufpool.hpp)
  ~Seq() { bufpool().put(p); } Seq(const Seq&) = delete; Seq& operator=(const Seq&) = delete;
  Seq(Seq&& o) noexcept : T(o.T), C(o.C), p(o.p) { o.p = nullptr; } Seq& operator=(Seq&& o) noexcept { if (this != &o) { bufpool().put(p); T = o.T; C = o.C; p = o.p; o.p = nullptr; } return *this; }
  float* row(long t) { return p + (t + PADR) * C; } const float* row(long t) const { return p + (t + PADR) * C; } };

// sin for 4 floats through double precision (range reduction by pi/2 in two parts, Cephes polynomials): correctly rounded to
// float for all practical arguments, which is at least as accurate as the library sin the reference uses
static inline __m128 sin4(__m128 xf) {
  const __m256d t = _mm256_cvtps_pd(xf), kd = _mm256_round_pd(_mm256_mul_pd(t, _mm256_set1_pd(0.63661977236758134308)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256d r = _mm256_fnmadd_pd(kd, _mm256_set1_pd(1.57079632679489655800e+00), t); r = _mm256_fnmadd_pd(kd, _mm256_set1_pd(6.12323399573676603587e-17), r);
  const __m256d z = _mm256_mul_pd(r, r);
  __m256d ps = _mm256_set1_pd(1.58962301576546568060e-10); ps = _mm256_fmadd_pd(ps, z, _mm256_set1_pd(-2.50507477628578072866e-8)); ps = _mm256_fmadd_pd(ps, z, _mm256_set1_pd(2.75573136213857245213e-6));
  ps = _mm256_fmadd_pd(ps, z, _mm256_set1_pd(-1.98412698295895385996e-4)); ps = _mm256_fmadd_pd(ps, z, _mm256_set1_pd(8.33333333332211858878e-3)); ps = _mm256_fmadd_pd(ps, z, _mm256_set1_pd(-1.66666666666666307295e-1));
  const __m256d s = _mm256_fmadd_pd(_mm256_mul_pd(r, z), ps, r);
  __m256d pc = _mm256_set1_pd(-1.13585365213876817300e-11); pc = _mm256_fmadd_pd(pc, z, _mm256_set1_pd(2.08757008419747316778e-9)); pc = _mm256_fmadd_pd(pc, z, _mm256_set1_pd(-2.75573141792967388112e-7));
  pc = _mm256_fmadd_pd(pc, z, _mm256_set1_pd(2.48015872888517045348e-5)); pc = _mm256_fmadd_pd(pc, z, _mm256_set1_pd(-1.38888888888730564116e-3)); pc = _mm256_fmadd_pd(pc, z, _mm256_set1_pd(4.16666666666665929218e-2));
  const __m256d c = _mm256_fmadd_pd(_mm256_mul_pd(z, z), pc, _mm256_fnmadd_pd(z, _mm256_set1_pd(0.5), _mm256_set1_pd(1.0)));
  const __m128i q = _mm256_cvtpd_epi32(kd); const __m256i q64 = _mm256_cvtepi32_epi64(q);
  const __m256d odd = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(q64, _mm256_set1_epi64x(1)), _mm256_set1_epi64x(1)));
  const __m256d neg = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_and_si256(q64, _mm256_set1_epi64x(2)), 62));   // bit 1 of the quadrant -> the sign bit
  return _mm256_cvtpd_ps(_mm256_xor_pd(_mm256_blendv_pd(s, c, odd), neg)); }
// x + sin(x * a)^2 * ib per channel, in fp32 with the reference's order of operations; in place or into y
inline void snake(const Seq& x, Seq& y, const std::vector<float>& a, const std::vector<float>& ib) { const long C = x.C;
#pragma omp parallel for schedule(static)
  for (long t = 0; t < x.T; ++t) { const float* xr = x.row(t); float* yr = y.row(t);
    for (long c = 0; c < C; c += 4) { const __m128 xv = _mm_loadu_ps(xr + c), s = sin4(_mm_mul_ps(xv, _mm_loadu_ps(a.data() + c))); _mm_storeu_ps(yr + c, _mm_add_ps(xv, _mm_mul_ps(_mm_loadu_ps(ib.data() + c), _mm_mul_ps(s, s)))); } } }

// tap: one packed [Cout][K] matrix for a convolution (K = k * Cin, tap-major), or one per output phase for a transposed
// convolution (K = 2 * Cin: the tap on x[t], then the tap on x[t - 1])
struct Conv { long Cout = 0, Cin = 0; int k = 1, dil = 1, stride = 1; bool transposed = false; std::vector<PackedB> tap; std::vector<float> b; };
// per-thread work buffers (im2col block, GEMM output, GEMM packing) that survive between convolutions: a fresh, zero-filled
// 5.5 MB vector per thread per convolution cost more than a tenth of the decode
struct Scratch { std::vector<float> A, P, abuf; };
inline Scratch& scratch() { static thread_local Scratch s; return s; }
struct Snk { std::vector<float> a, ib; };
struct Res { Snk s1, s2; Conv c7, c1; };
struct Blk { Snk s; Conv up; Res r[3]; };

// weight = v * (g / |v|), one norm per index of dimension 0 (v: [d0][d1][k])
inline std::vector<float> eff_weight(magi2::Weights& W, const std::string& n) { auto& vt = W.ck.get(n + ".weight_v"); const std::vector<float> v = W.f32(n + ".weight_v"), g = W.f32(n + ".weight_g"); const long d0 = vt.shape[0], per = vt.shape[1] * vt.shape[2]; std::vector<float> w(v.size());
#pragma omp parallel for schedule(static)
  for (long i = 0; i < d0; ++i) { double ss = 0; for (long j = 0; j < per; ++j) ss += (double)v[i * per + j] * v[i * per + j]; const float sc = g[i] / (float)std::sqrt(ss); for (long j = 0; j < per; ++j) w[i * per + j] = v[i * per + j] * sc; }
  return w; }
struct Decoder { Conv first, last; Blk blk[5]; Snk fin; std::function<void(const std::string&, const Seq&)> tap;
  explicit Decoder(Checkpoint& ck, const std::string& prefix = "pretransform.model.decoder.") { magi2::Weights W(ck); const std::string p = prefix + "layers.";
    first = conv(W, p + "0", 1, false); for (int i = 0; i < 5; ++i) { const std::string b = p + std::to_string(i + 1) + ".layers."; blk[i].s = snk(W, b + "0"); const auto& vt = ck.get(b + "1.weight_v"); blk[i].up = conv(W, b + "1", 1, true); blk[i].up.stride = (int)vt.shape[2] / 2;
      for (int r = 0; r < 3; ++r) { const std::string u = b + std::to_string(r + 2) + ".layers."; const int d[3] = {1, 3, 9}; blk[i].r[r].s1 = snk(W, u + "0"); blk[i].r[r].c7 = conv(W, u + "1", d[r], false); blk[i].r[r].s2 = snk(W, u + "2"); blk[i].r[r].c1 = conv(W, u + "3", 1, false); } }
    fin = snk(W, p + "6"); last = conv(W, p + "7", 1, false); }
  static Snk snk(magi2::Weights& W, const std::string& n) { Snk s; s.a = W.f32(n + ".alpha"); s.ib = W.f32(n + ".beta"); for (auto& v : s.a) v = std::exp(v); for (auto& v : s.ib) v = 1.0f / (std::exp(v) + 0.000000001f); return s; }
  static Conv conv(magi2::Weights& W, const std::string& n, int dil, bool transposed) { auto& vt = W.ck.get(n + ".weight_v"); const std::vector<float> w = eff_weight(W, n); const long d0 = vt.shape[0], d1 = vt.shape[1], k = vt.shape[2];
    Conv c; c.k = (int)k; c.dil = dil; c.transposed = transposed; c.Cout = transposed ? d1 : d0; c.Cin = transposed ? d0 : d1; if (W.ck.has(n + ".bias")) c.b = W.f32(n + ".bias"); else c.b.assign(c.Cout, 0.0f);
    if (!transposed) { std::vector<float> wt((size_t)c.Cout * k * c.Cin); for (long o = 0; o < c.Cout; ++o) for (long j = 0; j < k; ++j) for (long i = 0; i < c.Cin; ++i) wt[(o * k + j) * c.Cin + i] = w[(o * d1 + i) * k + j]; c.tap.push_back(pack_b(wt.data(), c.Cout, k * c.Cin)); }
    else { const long s = k / 2; c.stride = (int)s; std::vector<float> wt((size_t)c.Cout * 2 * c.Cin); for (long r = 0; r < s; ++r) { for (long o = 0; o < c.Cout; ++o) for (long i = 0; i < c.Cin; ++i) { wt[o * 2 * c.Cin + i] = w[(i * d1 + o) * k + r]; wt[o * 2 * c.Cin + c.Cin + i] = w[(i * d1 + o) * k + r + s]; } c.tap.push_back(pack_b(wt.data(), c.Cout, 2 * c.Cin)); } }
    return c; }
  // "same" convolution: y[t] = b + sum_j W_j x[t + (j - (k - 1) / 2) * dil] [+ add[t]]. Blocks of 96 rows: the block's k shifted row
  // windows are laid side by side in a cache-sized buffer and go through one GEMM, so x and y are each passed once.
  static Seq conv_fwd(const Conv& c, const Seq& x, const Seq* add = nullptr) { Seq y(x.T, c.Cout); const long K = (long)c.k * c.Cin, MB = 96, nb = (x.T + MB - 1) / MB; const int h = (c.k - 1) / 2;
#pragma omp parallel
    { Scratch& S = scratch(); if (c.k > 1 && (long)S.A.size() < MB * K) S.A.resize(MB * K); std::vector<float> &A = S.A, &abuf = S.abuf;
#pragma omp for schedule(static)
      for (long b = 0; b < nb; ++b) { const long t0 = b * MB, mb = std::min(MB, x.T - t0); const float* ap = x.row(t0);
        if (c.k > 1) { for (long i = 0; i < mb; ++i) for (int j = 0; j < c.k; ++j) memcpy(A.data() + i * K + (long)j * c.Cin, x.row(t0 + i + (long)(j - h) * c.dil), c.Cin * sizeof(float)); ap = A.data(); }
        sgemm_packed_st(ap, K, mb, c.tap[0], y.row(t0), c.Cout, false, abuf);
        for (long i = 0; i < mb; ++i) { float* r = y.row(t0 + i); if (add) { const float* ad = add->row(t0 + i); for (long n = 0; n < c.Cout; ++n) r[n] += c.b[n] + ad[n]; } else for (long n = 0; n < c.Cout; ++n) r[n] += c.b[n]; } } }
    return y; }
  // transposed convolution, kernel 2s, stride s, padding s / 2: output o = t * s + r - s / 2 gets x[t] . W_r + x[t - 1] . W_{r + s}
  static Seq up_fwd(const Conv& c, const Seq& x) { const long s = c.stride, pad = s / 2, T = x.T, K = 2 * c.Cin, MB = 96, nb = (T + 1 + MB - 1) / MB; Seq y(T * s, c.Cout);
#pragma omp parallel
    { Scratch& S = scratch(); if ((long)S.A.size() < MB * K) S.A.resize(MB * K); if ((long)S.P.size() < MB * c.Cout) S.P.resize(MB * c.Cout); std::vector<float> &A = S.A, &P = S.P, &abuf = S.abuf;
#pragma omp for schedule(static)
      for (long b = 0; b < nb; ++b) { const long t0 = b * MB, mb = std::min(MB, T + 1 - t0);
        for (long i = 0; i < mb; ++i) { memcpy(A.data() + i * K, x.row(t0 + i), c.Cin * sizeof(float)); memcpy(A.data() + i * K + c.Cin, x.row(t0 + i - 1), c.Cin * sizeof(float)); }
        for (long r = 0; r < s; ++r) { sgemm_packed_st(A.data(), K, mb, c.tap[r], P.data(), c.Cout, false, abuf);
          for (long i = 0; i < mb; ++i) { const long o = (t0 + i) * s + r - pad; if (o < 0 || o >= T * s) continue; float* d = y.row(o); const float* q = P.data() + i * c.Cout; for (long n = 0; n < c.Cout; ++n) d[n] = q[n] + c.b[n]; } } } }
    return y; }
  void emit(const std::string& n, const Seq& s) { if (tap) tap(n, s); }
  double t_conv = 0, t_snake = 0;   // seconds spent in the two kinds of work during the last decode
  // latent [64][L] (channel-major, as the sampler holds it) -> wave [L * 2048][2] in the 51.2 kHz layout
  Seq decode(const float* lat, long L) { t_conv = t_snake = 0; double t0 = omp_get_wtime(); auto lap = [&](double& acc) { const double t = omp_get_wtime(); acc += t - t0; t0 = t; };
    Seq x(L, ZC); for (long t = 0; t < L; ++t) for (int c = 0; c < ZC; ++c) x.row(t)[c] = lat[(size_t)c * L + t];
    x = conv_fwd(first, x); lap(t_conv); emit("layer0", x);
    for (int i = 0; i < 5; ++i) { Blk& b = blk[i]; snake(x, x, b.s.a, b.s.ib); lap(t_snake); if (i == 0) emit("b1.snake", x); x = up_fwd(b.up, x); lap(t_conv); if (i == 0) emit("b1.up", x);
      for (int r = 0; r < 3; ++r) { Seq a(x.T, x.C); snake(x, a, b.r[r].s1.a, b.r[r].s1.ib); lap(t_snake); Seq h = conv_fwd(b.r[r].c7, a); a = Seq(); lap(t_conv); snake(h, h, b.r[r].s2.a, b.r[r].s2.ib); lap(t_snake);
        x = conv_fwd(b.r[r].c1, h, &x); lap(t_conv); if (i == 0 && r < 2) emit("b1.res" + std::to_string(r), x); }
      emit("layer" + std::to_string(i + 1), x); }
    snake(x, x, fin.a, fin.ib); lap(t_snake); emit("layer6", x); x = conv_fwd(last, x); lap(t_conv); emit("layer7", x); return x; } };
}  // namespace mref::avae
