// Wan 2.2 VAE encoder for ONE image: the reference-image path of MAGI-2. CPU, fp32 (SandAI encodes references with the fp32
// encoder; the fork does the same: nodes_magi2.encode_reference). Replaces the PyTorch path of the side-process.
// Semantics from the fork @ b7e50fb: comfy/ldm/wan/vae2_2.py (WanVAE.encode, Encoder3d, Down_ResidualBlock, ResidualBlock, Resample,
// AvgDown3D, patchify), comfy/ldm/wan/vae.py (CausalConv3d, RMS_norm, AttentionBlock), comfy/sd.py (VAE.encode: x * 2 - 1),
// comfy/latent_formats.py (Magi2.normalize) and the checkpoint vae/magi2_wan2.2_vae_fp32.safetensors (86 encoder tensors, fp32).
//   pixels [h][w][3] (h, w multiples of 32) -> signed, rounded to bf16 -> 2x2 patchify to 12 channels at h/2 x w/2
//   conv1 12->160 | stage 0: 2 blocks at 160, down x2 | stage 1: blocks 160->320, 320, down x2 | stage 2: blocks 320->640, 640,
//   down x2 | stage 3: 2 blocks at 640 | middle: block, single-head attention over all positions, block | RMS, SiLU, conv 640->96 |
//   1x1 conv 96->96, first 48 channels = mean | (mean - latent mean) * (1 / latent std)
// What a single frame makes of the video encoder (all of it follows from the fork's code path for the first chunk):
//   - every causal 3x3x3 convolution sees two zero frames before the image, so only its LAST temporal slice acts: a 3x3 convolution
//   - the temporal convolutions of the two "3D" downsamplings are skipped for the first chunk
//   - a down stage adds a shortcut: the 2x2 mean of its input. In the two stages that also halve time the shortcut averages the
//     image with a zero frame placed BEFORE it and interleaves the two: output channel 2c is 0 and channel 2c + 1 is the 2x2 mean
//     of input channel c (so half of the shortcut is zero for an image)
//   - residual block: RMS over channels with a learned gain -> SiLU -> conv -> RMS -> SiLU -> conv, plus the input (1x1 conv when
//     the width changes); downsampling: zero padding on the right and bottom only, 3x3 convolution with stride 2
// Maps are channel-last with a one-pixel zero border, so a 3x3 window is three contiguous runs; blocks of 96 output positions are
// laid out as rows of a matrix and go through the fp32 GEMM (sgemm_avx2.hpp).
#pragma once
#include <omp.h>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
#include "magi2.hpp"
#include "bufpool.hpp"
#include "sgemm_avx2.hpp"
#include "turbo_vae.hpp"   // kMean, kStd: the Wan 2.2 latent statistics
#include "vexp.hpp"
#include "image.hpp"
namespace mref::wenc {
struct Map { long H = 0, W = 0, C = 0; float* d = nullptr;   // [H + 2][W + 2][C]; the border is zero, the interior is left for the producer
  Map() {} Map(long h, long w, long c) : H(h), W(w), C(c) { d = (float*)bufpool().get((size_t)(h + 2) * (w + 2) * c * sizeof(float));   // possibly a reused block (bufpool.hpp)
    memset(at(-1, -1), 0, (size_t)(w + 2) * c * sizeof(float)); memset(at(h, -1), 0, (size_t)(w + 2) * c * sizeof(float)); for (long y = 0; y < h; ++y) { memset(at(y, -1), 0, c * sizeof(float)); memset(at(y, w), 0, c * sizeof(float)); } }
  Map(Map&& o) noexcept : H(o.H), W(o.W), C(o.C), d(o.d) { o.d = nullptr; } Map& operator=(Map&& o) noexcept { if (this != &o) { bufpool().put(d); H = o.H; W = o.W; C = o.C; d = o.d; o.d = nullptr; } return *this; }
  Map(const Map&) = delete; Map& operator=(const Map&) = delete; ~Map() { bufpool().put(d); }
  float* at(long y, long x) { return d + ((y + 1) * (W + 2) + (x + 1)) * C; } const float* at(long y, long x) const { return d + ((y + 1) * (W + 2) + (x + 1)) * C; } };
// weights [Cout][K], K = (dy * k + dx) * Cin + c
struct Conv { long Cout = 0, Cin = 0; int k = 1, stride = 1; PackedB P; std::vector<float> b; };
// rows: keep only the first `rows` output channels (the mean half of the last 1x1 convolution)
inline Conv load_conv(magi2::Weights& W, const std::string& name, int stride = 1, long rows = -1) { auto& t = W.ck.get(name + ".weight"); if (t.dtype != "F32" || (t.shape.size() != 4 && t.shape.size() != 5)) throw std::runtime_error("conv tensor " + name);
  Conv c; c.Cout = rows > 0 ? rows : t.shape[0]; c.Cin = t.shape[1]; c.stride = stride; const bool d3 = t.shape.size() == 5; const long kt = d3 ? t.shape[2] : 1, ky = t.shape[d3 ? 3 : 2], kx = t.shape[d3 ? 4 : 3]; if (ky != kx || (ky != 1 && ky != 3)) throw std::runtime_error("conv kernel " + name);
  c.k = (int)ky; const long taps = ky * kx, K = taps * c.Cin; const float* src = (const float*)t.data + (kt - 1) * taps;   // the last temporal slice
  std::vector<float> w((size_t)c.Cout * K);
#pragma omp parallel for schedule(static)
  for (long n = 0; n < c.Cout; ++n) for (long ci = 0; ci < c.Cin; ++ci) for (long tp = 0; tp < taps; ++tp) w[n * K + tp * c.Cin + ci] = src[(n * c.Cin + ci) * kt * taps + tp];
  c.b = W.f32(name + ".bias"); c.b.resize(c.Cout); c.P = pack_b(w.data(), c.Cout, K); return c; }
struct Scratch { std::vector<float> A, Y, abuf; };
inline Scratch& scratch() { static thread_local Scratch s; return s; }   // im2col block, GEMM output, GEMM packing: kept per thread across calls
// y = conv(x) + bias [+ add]. k = 3, stride 1: zero padding 1. k = 3, stride 2: zero padding on the right and bottom. k = 1: none.
inline Map conv(const Conv& c, const Map& x, const Map* add = nullptr) { if (x.C != c.Cin || (c.stride == 2 && (x.H % 2 || x.W % 2))) throw std::runtime_error("conv: shape");
  const long Ho = x.H / c.stride, Wo = x.W / c.stride, K = (long)c.k * c.k * c.Cin, seg = (long)c.k * c.Cin, np = Ho * Wo;
  // 96 rows per GEMM, fewer when the map is too small to give every thread work
  const long MB = std::min(96L, std::max(12L, (np / (2L * omp_get_max_threads()) + 5) / 6 * 6)), nb = (np + MB - 1) / MB;
  const int off = (c.k == 3 && c.stride == 1) ? 1 : 0; Map y(Ho, Wo, c.Cout);
#pragma omp parallel
  { Scratch& S = scratch(); if (S.A.size() < (size_t)MB * K) S.A.resize((size_t)MB * K); if (S.Y.size() < (size_t)MB * c.Cout) S.Y.resize((size_t)MB * c.Cout); std::vector<float> &A = S.A, &Y = S.Y, &abuf = S.abuf;
#pragma omp for schedule(dynamic, 1)
    for (long b = 0; b < nb; ++b) { const long p0 = b * MB, mb = std::min(MB, np - p0);
      for (long i = 0; i < mb; ++i) { const long yy = (p0 + i) / Wo, xx = (p0 + i) % Wo; for (int dy = 0; dy < c.k; ++dy) memcpy(A.data() + i * K + dy * seg, x.at(yy * c.stride + dy - off, xx * c.stride - off), seg * sizeof(float)); }
      sgemm_packed_st(A.data(), K, mb, c.P, Y.data(), c.Cout, false, abuf);
      for (long i = 0; i < mb; ++i) { const long yy = (p0 + i) / Wo, xx = (p0 + i) % Wo; float* o = y.at(yy, xx); const float* s = Y.data() + i * c.Cout;
        if (add) { const float* a = add->at(yy, xx); for (long n = 0; n < c.Cout; ++n) o[n] = s[n] + c.b[n] + a[n]; } else for (long n = 0; n < c.Cout; ++n) o[n] = s[n] + c.b[n]; } } }
  return y; }
// RMS_norm: x / max(|x|_2, 1e-12) * sqrt(C) * gamma, then SiLU when asked. y may be x.
inline void norm_act(const Map& x, const std::vector<float>& gamma, Map& y, bool silu) { const long C = x.C; const float scale = (float)std::sqrt((double)C);
#pragma omp parallel for schedule(static)
  for (long yy = 0; yy < x.H; ++yy) for (long xx = 0; xx < x.W; ++xx) { const float* s = x.at(yy, xx); float* o = y.at(yy, xx); __m256 acc = _mm256_setzero_ps(); long c = 0;
      for (; c + 8 <= C; c += 8) { const __m256 v = _mm256_loadu_ps(s + c); acc = _mm256_fmadd_ps(v, v, acc); }
      alignas(32) float t[8]; _mm256_store_ps(t, acc); float ss = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7])); for (; c < C; ++c) ss += s[c] * s[c];
      const float nrm = std::max(std::sqrt(ss), 1e-12f); const __m256 vn = _mm256_set1_ps(nrm), vs = _mm256_set1_ps(scale), one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
      for (c = 0; c + 8 <= C; c += 8) { __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_div_ps(_mm256_loadu_ps(s + c), vn), vs), _mm256_loadu_ps(gamma.data() + c));
        if (silu) v = _mm256_div_ps(v, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, v)))); _mm256_storeu_ps(o + c, v); }
      for (; c < C; ++c) { float v = s[c] / nrm * scale * gamma[c]; if (silu) v = v / (1.0f + std::exp(-v)); o[c] = v; } } }
struct Res { std::vector<float> g1, g2; Conv c1, c2, sc; bool has_sc = false; };
inline Res load_res(magi2::Weights& W, const std::string& p) { Res r; r.g1 = W.f32(p + ".residual.0.gamma"); r.c1 = load_conv(W, p + ".residual.2"); r.g2 = W.f32(p + ".residual.3.gamma"); r.c2 = load_conv(W, p + ".residual.6");
  r.has_sc = W.ck.has(p + ".shortcut.weight"); if (r.has_sc) r.sc = load_conv(W, p + ".shortcut"); return r; }
inline Map res_fwd(const Res& r, const Map& x) { Map t(x.H, x.W, x.C); norm_act(x, r.g1, t, true); Map u = conv(r.c1, t); t = Map(); norm_act(u, r.g2, u, true);
  if (r.has_sc) { const Map s = conv(r.sc, x); return conv(r.c2, u, &s); } return conv(r.c2, u, &x); }
struct Encoder { Conv conv1, head, zconv, qkv, proj; struct Stage { Res r[2]; Conv down; bool has_down = false, half = false; } st[4]; Res mid0, mid2; std::vector<float> g_attn, g_head; float in_lut[256];
  std::function<void(const std::string&, const Map&)> tap; double t_attn = 0, t_last = 0; std::vector<std::pair<std::string, double>> times;   // seconds per stage of the last encode
  explicit Encoder(Checkpoint& ck) { magi2::Weights W(ck); const std::string e = "encoder."; conv1 = load_conv(W, e + "conv1"); if (conv1.Cin != 12) throw std::runtime_error("not a Wan 2.2 encoder (patchified input expected)");
    for (int i = 0; i < 4; ++i) { const std::string p = e + "downsamples." + std::to_string(i) + ".downsamples."; st[i].r[0] = load_res(W, p + "0"); st[i].r[1] = load_res(W, p + "1"); st[i].has_down = ck.has(p + "2.resample.1.weight");
      if (st[i].has_down) { st[i].down = load_conv(W, p + "2.resample.1", 2); st[i].half = ck.has(p + "2.time_conv.weight"); if (st[i].half ? st[i].r[1].c2.Cout != 2 * st[i].r[0].c1.Cin : st[i].r[1].c2.Cout != st[i].r[0].c1.Cin) throw std::runtime_error("unexpected shortcut grouping in stage " + std::to_string(i)); } }
    mid0 = load_res(W, e + "middle.0"); mid2 = load_res(W, e + "middle.2"); g_attn = W.f32(e + "middle.1.norm.gamma"); qkv = load_conv(W, e + "middle.1.to_qkv"); proj = load_conv(W, e + "middle.1.proj");
    g_head = W.f32(e + "head.0.gamma"); head = load_conv(W, e + "head.2"); zconv = load_conv(W, "conv1", 1, tvae::ZC); if (head.Cout != 2 * tvae::ZC || zconv.Cin != 2 * tvae::ZC) throw std::runtime_error("unexpected latent width");
    // pixel value -> encoder input, with the fork's operation order: p / 255, * 2 - 1, rounded to bf16, (+ 1) / 2, * 2 - 1 (all fp32)
    for (int u = 0; u < 256; ++u) { const float p = (float)u / 255.0f; const float s = magi2::bf16_round(p * 2.0f - 1.0f); const float q = (s + 1.0f) / 2.0f; in_lut[u] = q * 2.0f - 1.0f; } }
  // main + shortcut of a down stage (see the header)
  static void add_shortcut(Map& m, const Map& x, bool half) {
#pragma omp parallel for schedule(static)
    for (long yy = 0; yy < m.H; ++yy) for (long xx = 0; xx < m.W; ++xx) { float* o = m.at(yy, xx); const float *a = x.at(2 * yy, 2 * xx), *b = a + x.C, *c = x.at(2 * yy + 1, 2 * xx), *e = c + x.C;
        if (half) for (long n = 0; n < x.C; ++n) o[2 * n + 1] += (a[n] + b[n] + c[n] + e[n]) * 0.25f;   // channel 2n would get the mean of the zero frame
        else for (long n = 0; n < x.C; ++n) o[n] += (a[n] + b[n] + c[n] + e[n]) * 0.25f; } }
  // single-head attention over all positions (dimension C), residual
  Map attention(const Map& x) { const long N = x.H * x.W, C = x.C; Map nx(x.H, x.W, C); norm_act(x, g_attn, nx, false); const Map q3 = conv(qkv, nx); nx = Map();
    std::vector<float> Q((size_t)N * C), Kt((size_t)N * C), Vt((size_t)C * N), S((size_t)N * N), O((size_t)N * C);
#pragma omp parallel for schedule(static)
    for (long p = 0; p < N; ++p) { const float* s = q3.at(p / x.W, p % x.W); memcpy(Q.data() + p * C, s, C * sizeof(float)); memcpy(Kt.data() + p * C, s + C, C * sizeof(float)); for (long c = 0; c < C; ++c) Vt[c * N + p] = s[2 * C + c]; }
    { const PackedB pk = pack_b(Kt.data(), N, C); sgemm_packed(Q.data(), C, N, pk, S.data(), N); }
    const float sc = 1.0f / std::sqrt((float)C);
#pragma omp parallel for schedule(static)
    for (long p = 0; p < N; ++p) { float* s = S.data() + p * N; const float mx = max_scaled(s, N, sc, -1e30f); const float inv = (float)(1.0 / exp_scale_sum(s, N, sc, mx)); for (long j = 0; j < N; ++j) s[j] *= inv; }
    { const PackedB pv = pack_b(Vt.data(), C, N); sgemm_packed(S.data(), N, N, pv, O.data(), C); }
    Map o(x.H, x.W, C);
#pragma omp parallel for schedule(static)
    for (long p = 0; p < N; ++p) memcpy(o.at(p / x.W, p % x.W), O.data() + p * C, C * sizeof(float));
    return conv(proj, o, &x); }
  // pixels of the prepared reference image (img::reference_pixels) -> normalised reference latent [48][h / 16][w / 16]
  std::vector<float> encode(const img::Image& px, long& lh, long& lw) { if (px.w % 32 || px.h % 32 || px.w < 32 || px.h < 32) throw std::runtime_error("encoder input must be a multiple of 32 pixels on both sides");
    const double t0 = omp_get_wtime(); double tl = t0; times.clear(); auto lap = [&](const char* n) { const double t = omp_get_wtime(); times.push_back({n, t - tl}); tl = t; }; const long H = px.h / 2, W = px.w / 2; Map x(H, W, 12);   // patchify: channel (c * 2 + dx) * 2 + dy <- pixel (2y + dy, 2x + dx), colour c
#pragma omp parallel for schedule(static)
    for (long yy = 0; yy < H; ++yy) for (long xx = 0; xx < W; ++xx) { float* o = x.at(yy, xx); for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) { const uint8_t* p = px.row((int)(2 * yy + dy)) + (2 * xx + dx) * 3; for (int c = 0; c < 3; ++c) o[(c * 2 + dx) * 2 + dy] = in_lut[p[c]]; } }
    if (tap) tap("patch", x);
    x = conv(conv1, x); if (tap) tap("conv1", x); lap("conv1");
    for (int i = 0; i < 4; ++i) { const std::string n = "d" + std::to_string(i); Map m = res_fwd(st[i].r[0], x); if (tap) tap(n + ".0", m); m = res_fwd(st[i].r[1], m); if (tap) tap(n + ".1", m);
      if (st[i].has_down) { m = conv(st[i].down, m); if (tap) tap(n + ".2", m); add_shortcut(m, x, st[i].half); }
      else {
#pragma omp parallel for schedule(static)
        for (long yy = 0; yy < m.H; ++yy) { float* o = m.at(yy, 0); const float* s = x.at(yy, 0); for (long j = 0; j < m.W * m.C; ++j) o[j] += s[j]; } }
      x = std::move(m); if (tap) tap(n, x); lap(i == 0 ? "stage 0" : i == 1 ? "stage 1" : i == 2 ? "stage 2" : "stage 3"); }
    x = res_fwd(mid0, x); if (tap) tap("mid0", x); const double ta = omp_get_wtime(); x = attention(x); t_attn = omp_get_wtime() - ta; if (tap) tap("mid1", x); x = res_fwd(mid2, x); if (tap) tap("mid2", x); lap("middle");
    norm_act(x, g_head, x, true); x = conv(head, x); if (tap) tap("head", x); x = conv(zconv, x); if (tap) tap("mu", x);
    lh = x.H; lw = x.W; std::vector<float> lat((size_t)tvae::ZC * lh * lw);
    for (int c = 0; c < tvae::ZC; ++c) { const float mean = tvae::kMean[c], inv = 1.0f / tvae::kStd[c]; for (long yy = 0; yy < lh; ++yy) for (long xx = 0; xx < lw; ++xx) lat[((size_t)c * lh + yy) * lw + xx] = (x.at(yy, xx)[c] - mean) * inv; }
    lap("head"); t_last = omp_get_wtime() - t0; return lat; }
};
}  // namespace mref::wenc
