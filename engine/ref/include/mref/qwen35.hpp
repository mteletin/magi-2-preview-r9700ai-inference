// Qwen3.5-27B text model as MAGI-2 uses it: token ids -> residual stream after layer `out_layer` (default 61 = two layers
// below the top, no final norm; fork Magi2TEModel layer_idx=-3, SandAI hidden_states[-3]). CPU, fp32 activations, INT8
// ConvRot weights used as stored (activations are rotated, the integer weights are never rewritten).
// Layers: 3 of 4 are Gated DeltaNet ("linear attention"), every 4th is causal softmax attention with 24 query / 4 key-value
// heads, a per-channel sigmoid output gate and RoPE on the first 64 of 256 dims. Every layer ends in a SwiGLU MLP.
// The matrix products go through a replaceable backend (`lin`), so the GPU engine can take them over one by one.
#pragma once
#include "hadamard.hpp"
#include "safetensors.hpp"
#include "sgemm_avx2.hpp"
#include <chrono>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace mref {
struct Q35Lin { const int8_t* q = nullptr; const float* s = nullptr; long N = 0, K = 0; int group = 256; std::string name; };

namespace q35 {
// 16 INT8 weight rows x kc columns -> bp[kc][16] fp32 (the GEMM micro-panel), 8x8 transposes.
static inline void pack_b16_i8(const int8_t* q, long K, long n0, long N, long k0, long kc, float* bp) {
  for (int h = 0; h < 2; ++h) {
    const int8_t* row[8]; static const int8_t zeros[64] = {0};
    for (long k = 0; k < kc; k += 8) {
      __m256 r[8];
      for (int i = 0; i < 8; ++i) { long n = n0 + h * 8 + i; row[i] = n < N ? q + n * K + k0 + k : zeros; r[i] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)row[i]))); }
      __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]), t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
      __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]), t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
      __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE), u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
      __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE), u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
      float* d = bp + k * 16 + h * 8;
      _mm256_storeu_ps(d + 0 * 16, _mm256_permute2f128_ps(u0, u4, 0x20)); _mm256_storeu_ps(d + 1 * 16, _mm256_permute2f128_ps(u1, u5, 0x20));
      _mm256_storeu_ps(d + 2 * 16, _mm256_permute2f128_ps(u2, u6, 0x20)); _mm256_storeu_ps(d + 3 * 16, _mm256_permute2f128_ps(u3, u7, 0x20));
      _mm256_storeu_ps(d + 4 * 16, _mm256_permute2f128_ps(u0, u4, 0x31)); _mm256_storeu_ps(d + 5 * 16, _mm256_permute2f128_ps(u1, u5, 0x31));
      _mm256_storeu_ps(d + 6 * 16, _mm256_permute2f128_ps(u2, u6, 0x31)); _mm256_storeu_ps(d + 7 * 16, _mm256_permute2f128_ps(u3, u7, 0x31)); } }
}
// Y[M,N] = Xr[M,K] . q[N,K]^T * s[n], Xr already rotated. Weights are read once per 96-row block of X, straight from the
// mapped checkpoint. K must be a multiple of 8.
inline void gemm_i8w(const float* X, long M, const Q35Lin& L, float* Y) {
  constexpr long MB = 96, PC = 8; const long K = L.K, N = L.N, np = (N + 15) / 16, mt = (M + MB - 1) / MB, pcs = (np + PC - 1) / PC;
#pragma omp parallel
  { std::vector<float> abuf(sg::KC * MB + 64), bbuf(sg::KC * 16 + 64);
    float* ap = (float*)(((uintptr_t)abuf.data() + 31) & ~(uintptr_t)31); float* bp = (float*)(((uintptr_t)bbuf.data() + 31) & ~(uintptr_t)31);
#pragma omp for collapse(2) schedule(dynamic, 1)
    for (long ti = 0; ti < mt; ++ti) for (long cj = 0; cj < pcs; ++cj) { const long m0b = ti * MB, m1b = std::min(M, m0b + MB), p0 = cj * PC, p1 = std::min(np, p0 + PC);
      for (long k0 = 0; k0 < K; k0 += sg::KC) { const long kc = std::min(sg::KC, K - k0); const bool acc = k0 > 0;
        for (long m0 = m0b; m0 < m1b; m0 += 6) sg::pack_a6(X, K, M, m0, k0, kc, ap + (m0 - m0b) / 6 * kc * 6);
        for (long pn = p0; pn < p1; ++pn) { const int nr = (int)std::min<long>(16, N - pn * 16); pack_b16_i8(L.q, K, pn * 16, N, k0, kc, bp);
          for (long m0 = m0b; m0 < m1b; m0 += 6) sg::ukernel(kc, ap + (m0 - m0b) / 6 * kc * 6, bp, Y + m0 * N + pn * 16, N, (int)std::min<long>(6, M - m0), nr, acc); } }
      for (long m = m0b; m < m1b; ++m) { float* y = Y + m * N; for (long n = p0 * 16; n < std::min(N, p1 * 16); ++n) y[n] *= L.s[n]; } } }
}
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
// rows of length dim: y = x * rsqrt(mean(x^2) + eps) * w   (torch F.rms_norm)
inline void rms_rows(const float* x, long rows, long dim, const float* w, float eps, float* y) {
#pragma omp parallel for schedule(static) if (rows * dim > 65536)
  for (long r = 0; r < rows; ++r) { const float* a = x + r * dim; double ss = 0; for (long k = 0; k < dim; ++k) ss += (double)a[k] * a[k];
    const float g = 1.0f / std::sqrt((float)(ss / dim) + eps); float* o = y + r * dim; for (long k = 0; k < dim; ++k) o[k] = a[k] * g * w[k]; }
}
inline float dotf(const float* a, const float* b, long n) { float s = 0;
#pragma omp simd reduction(+ : s)
  for (long i = 0; i < n; ++i) s += a[i] * b[i];
  return s; }
}  // namespace q35

struct Q35Layer {
  bool attn = false; std::vector<float> in_norm, post_norm;                     // weight + 1
  Q35Lin qkv, z, out; std::vector<float> wa, wb, conv, dt_bias, g_decay, gnorm;  // DeltaNet: conv [10240][4], g_decay = -exp(A_log)
  Q35Lin q, k, v, o; std::vector<float> qn, kn;                                  // attention: q_proj carries query + gate per head
  Q35Lin gate, up, down;
};

class Qwen35 {
 public:
  static constexpr int kLayers = 64, kHidden = 5120, kInter = 17408, kHeads = 24, kKv = 4, kHd = 256, kRot = 64;
  static constexpr int kLk = 16, kLv = 48, kLd = 128, kConvK = 4, kQk = kLk * kLd /*2048*/, kV = kLv * kLd /*6144*/;
  static constexpr float kEps = 1e-6f, kTheta = 1e7f;
  using LinFn = std::function<void(const Q35Lin&, const float* x, long M, float* y)>;  // y[M,N] = x[M,K] W^T, x in the model basis
  using TapFn = std::function<void(const std::string&, const float*, long rows, long cols)>;
  LinFn lin; TapFn tap; double t_lin = 0, t_delta = 0, t_attn = 0, t_other = 0; std::vector<Q35Layer> L; Q35Lin emb;

  explicit Qwen35(const std::string& path, int nlayers = 62) : f_(path) {
    const std::string P = "model.language_model.";
    emb = qlin(P + "embed_tokens"); L.resize(nlayers);
    for (int i = 0; i < nlayers; ++i) { const std::string B = P + "layers." + std::to_string(i) + "."; Q35Layer& l = L[i]; l.attn = (i + 1) % 4 == 0;
      l.in_norm = plus1(f32(B + "input_layernorm.weight")); l.post_norm = plus1(f32(B + "post_attention_layernorm.weight"));
      if (l.attn) { l.q = qlin(B + "self_attn.q_proj"); l.k = qlin(B + "self_attn.k_proj"); l.v = qlin(B + "self_attn.v_proj"); l.o = qlin(B + "self_attn.o_proj");
        l.qn = plus1(f32(B + "self_attn.q_norm.weight")); l.kn = plus1(f32(B + "self_attn.k_norm.weight")); }
      else { l.qkv = qlin(B + "linear_attn.in_proj_qkv"); l.z = qlin(B + "linear_attn.in_proj_z"); l.out = qlin(B + "linear_attn.out_proj");
        l.wa = f32(B + "linear_attn.in_proj_a.weight"); l.wb = f32(B + "linear_attn.in_proj_b.weight"); l.conv = f32(B + "linear_attn.conv1d.weight");
        l.dt_bias = f32(B + "linear_attn.dt_bias"); l.g_decay = f32(B + "linear_attn.A_log"); for (auto& v : l.g_decay) v = -std::exp(v); l.gnorm = f32(B + "linear_attn.norm.weight"); }
      l.gate = qlin(B + "mlp.gate_proj"); l.up = qlin(B + "mlp.up_proj"); l.down = qlin(B + "mlp.down_proj"); }
    lin = [](const Q35Lin& W, const float* x, long M, float* y) { std::vector<float> xr(x, x + M * W.K); hadamard_rows(xr.data(), M, W.K, W.group); q35::gemm_i8w(xr.data(), M, W, y); };
  }
  // token embeddings in the model basis: row of the INT8 table * scale, rotated back
  std::vector<float> embed(const std::vector<int>& ids) const { const long T = (long)ids.size(), H = kHidden; std::vector<float> x(T * H);
    for (long t = 0; t < T; ++t) { const int8_t* q = emb.q + (long)ids[t] * H; const float s = emb.s[ids[t]]; float* o = x.data() + t * H; for (long k = 0; k < H; ++k) o[k] = (float)q[k] * s; }
    hadamard_rows(x.data(), T, H, emb.group); return x; }

  // residual stream [T][5120] after layer `out_layer` (0-based)
  std::vector<float> forward(const std::vector<int>& ids, int out_layer = 61) {
    const long T = (long)ids.size(), H = kHidden; std::vector<float> x = embed(ids), xn(T * H), h(T * H);
    if (tap) tap("embed", x.data(), T, H);
    for (int li = 0; li <= out_layer; ++li) { const Q35Layer& l = L.at(li); const std::string nm = "L" + std::to_string(li);
      { Tm t(t_other); q35::rms_rows(x.data(), T, H, l.in_norm.data(), kEps, xn.data()); }
      if (tap) tap(nm + ".in_norm", xn.data(), T, H);
      if (l.attn) attention(l, xn.data(), T, h.data(), nm); else deltanet(l, xn.data(), T, h.data(), nm);
      if (tap) tap(nm + ".mix", h.data(), T, H);
      for (long i = 0; i < T * H; ++i) x[i] += h[i];
      { Tm t(t_other); q35::rms_rows(x.data(), T, H, l.post_norm.data(), kEps, xn.data()); }
      std::vector<float> g(T * kInter), u(T * kInter);
      { Tm t(t_lin); lin(l.gate, xn.data(), T, g.data()); lin(l.up, xn.data(), T, u.data()); }
      { Tm t(t_other);
#pragma omp parallel for schedule(static)
        for (long i = 0; i < T * kInter; ++i) g[i] = q35::silu(g[i]) * u[i]; }
      { Tm t(t_lin); lin(l.down, g.data(), T, h.data()); }
      if (tap) tap(nm + ".mlp", h.data(), T, H);
      for (long i = 0; i < T * H; ++i) x[i] += h[i];
      if (tap) tap(nm + ".x", x.data(), T, H); }
    return x; }

 private:
  struct Tm { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(); explicit Tm(double& a) : acc(a) {} ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } };
  SafetensorsFile f_;
  std::vector<float> f32(const std::string& n) const { auto& t = f_.tensors.at(n); std::vector<float> v(t.numel());
    if (t.dtype == "F32") memcpy(v.data(), t.data, t.bytes);
    else if (t.dtype == "BF16") { auto p = (const uint16_t*)t.data; for (size_t i = 0; i < v.size(); ++i) { uint32_t u = (uint32_t)p[i] << 16; memcpy(&v[i], &u, 4); } }
    else throw std::runtime_error("unsupported dtype " + t.dtype + " for " + n);
    return v; }
  static std::vector<float> plus1(std::vector<float> v) { for (auto& x : v) x += 1.0f; return v; }
  Q35Lin qlin(const std::string& base) const {
    auto& w = f_.tensors.at(base + ".weight"); auto& s = f_.tensors.at(base + ".weight_scale"); auto& cq = f_.tensors.at(base + ".comfy_quant"); std::string meta((const char*)cq.data, cq.bytes);
    if (w.dtype != "I8" || s.dtype != "F32" || w.shape.size() != 2 || s.numel() != w.shape[0]) throw std::runtime_error("unexpected layout: " + base);
    if (meta.find("\"int8_tensorwise\"") == std::string::npos || meta.find("\"convrot\": true") == std::string::npos) throw std::runtime_error("expected int8 convrot: " + base);
    Q35Lin L; L.q = (const int8_t*)w.data; L.s = (const float*)s.data; L.N = w.shape[0]; L.K = w.shape[1]; L.name = base;
    auto gp = meta.find("convrot_groupsize\": "); if (gp != std::string::npos) L.group = atoi(meta.c_str() + gp + 20);
    if (L.K % L.group || L.K % 8) throw std::runtime_error("group does not divide K: " + base);
    return L; }

  void deltanet(const Q35Layer& l, const float* xn, long T, float* out, const std::string& nm) {
    const long H = kHidden, C = 2 * kQk + kV; std::vector<float> proj(T * C), z(T * kV), a(T * kLv), b(T * kLv);
    { Tm t(t_lin); lin(l.qkv, xn, T, proj.data()); lin(l.z, xn, T, z.data()); }
    if (tap) { tap(nm + ".qkv", proj.data(), T, C); tap(nm + ".z", z.data(), T, kV); }
    Tm tt(t_delta);
#pragma omp parallel for collapse(2) schedule(static)
    for (long t = 0; t < T; ++t) for (int hh = 0; hh < kLv; ++hh) { a[t * kLv + hh] = q35::dotf(xn + t * H, l.wa.data() + hh * H, H); b[t * kLv + hh] = q35::dotf(xn + t * H, l.wb.data() + hh * H, H); }
    if (tap) { tap(nm + ".a", a.data(), T, kLv); tap(nm + ".b", b.data(), T, kLv); }
    // causal depthwise conv (kernel 4) + SiLU
    std::vector<float> mix(T * C);
#pragma omp parallel for schedule(static)
    for (long t = 0; t < T; ++t) for (long c = 0; c < C; ++c) { float s = 0; for (int j = 0; j < kConvK; ++j) { long ti = t + j - (kConvK - 1); if (ti >= 0) s += l.conv[c * kConvK + j] * proj[ti * C + c]; } mix[t * C + c] = q35::silu(s); }
    if (tap) tap(nm + ".conv", mix.data(), T, C);
    // l2-normalise q and k per key head, q also scaled by 1/sqrt(128)
#pragma omp parallel for collapse(2) schedule(static)
    for (long t = 0; t < T; ++t) for (int kh = 0; kh < 2 * kLk; ++kh) { float* v = mix.data() + t * C + kh * kLd; double ss = 0; for (int i = 0; i < kLd; ++i) ss += (double)v[i] * v[i];
      float r = 1.0f / std::max((float)std::sqrt(ss), 1e-12f); if (kh < kLk) r *= 1.0f / std::sqrt((float)kLd); for (int i = 0; i < kLd; ++i) v[i] *= r; }
    // gated delta rule, one 128x128 state per value head; key head = value head / 3
    std::vector<float> core(T * kV);
#pragma omp parallel for schedule(dynamic, 1)
    for (int hh = 0; hh < kLv; ++hh) { const int kh = hh / (kLv / kLk); std::vector<float> S((size_t)kLd * kLd, 0.0f); float kv[kLd], dl[kLd];
      for (long t = 0; t < T; ++t) { const float* q = mix.data() + t * C + kh * kLd; const float* k = mix.data() + t * C + kQk + kh * kLd; const float* v = mix.data() + t * C + 2 * kQk + hh * kLd;
        const float beta = q35::sigmoid(b[t * kLv + hh]), decay = std::exp(l.g_decay[hh] * q35::softplus(a[t * kLv + hh] + l.dt_bias[hh]));
        for (int j = 0; j < kLd; ++j) kv[j] = 0;
        for (int i = 0; i < kLd; ++i) { float* Si = S.data() + (size_t)i * kLd; const float ki = k[i];
#pragma omp simd
          for (int j = 0; j < kLd; ++j) { Si[j] *= decay; kv[j] += ki * Si[j]; } }
        for (int j = 0; j < kLd; ++j) dl[j] = (v[j] - kv[j]) * beta;
        float* o = core.data() + t * kV + hh * kLd; for (int j = 0; j < kLd; ++j) o[j] = 0;
        for (int i = 0; i < kLd; ++i) { float* Si = S.data() + (size_t)i * kLd; const float ki = k[i], qi = q[i];
#pragma omp simd
          for (int j = 0; j < kLd; ++j) { Si[j] += ki * dl[j]; o[j] += qi * Si[j]; } } } }
    // gated RMSNorm per head (weight without +1), gate = SiLU(z)
#pragma omp parallel for collapse(2) schedule(static)
    for (long t = 0; t < T; ++t) for (int hh = 0; hh < kLv; ++hh) { float* o = core.data() + t * kV + hh * kLd; const float* zz = z.data() + t * kV + hh * kLd; double ss = 0; for (int j = 0; j < kLd; ++j) ss += (double)o[j] * o[j];
      const float g = 1.0f / std::sqrt((float)(ss / kLd) + kEps); for (int j = 0; j < kLd; ++j) o[j] = o[j] * g * l.gnorm[j] * q35::silu(zz[j]); }
    if (tap) tap(nm + ".gnorm", core.data(), T, kV);
    { Tm t(t_lin); lin(l.out, core.data(), T, out); }
  }

  void attention(const Q35Layer& l, const float* xn, long T, float* out, const std::string& nm) {
    const long QW = (long)kHeads * 2 * kHd, KW = (long)kKv * kHd; std::vector<float> qg(T * QW), k(T * KW), v(T * KW);
    { Tm t(t_lin); lin(l.q, xn, T, qg.data()); lin(l.k, xn, T, k.data()); lin(l.v, xn, T, v.data()); }
    if (tap) { tap(nm + ".q", qg.data(), T, QW); tap(nm + ".k", k.data(), T, KW); tap(nm + ".v", v.data(), T, KW); }
    Tm tt(t_attn);
    const int half = kRot / 2; std::vector<float> cs(T * half), sn(T * half);
    for (long t = 0; t < T; ++t) for (int i = 0; i < half; ++i) { const float inv = 1.0f / std::pow(kTheta, (float)(2 * i) / (float)kRot); const float ang = (float)t * inv; cs[t * half + i] = std::cos(ang); sn[t * half + i] = std::sin(ang); }
    auto norm_rope = [&](float* p, const float* w, long t) { double ss = 0; for (int i = 0; i < kHd; ++i) ss += (double)p[i] * p[i]; const float g = 1.0f / std::sqrt((float)(ss / kHd) + kEps);
      for (int i = 0; i < kHd; ++i) p[i] = p[i] * g * w[i];
      for (int i = 0; i < half; ++i) { const float c = cs[t * half + i], s = sn[t * half + i], a = p[i], b = p[i + half]; p[i] = a * c - b * s; p[i + half] = b * c + a * s; } };
    std::vector<float> qh((size_t)T * kHeads * kHd);  // [T][24][256], normalised + rotated queries
#pragma omp parallel for collapse(2) schedule(static)
    for (long t = 0; t < T; ++t) for (int hh = 0; hh < kHeads; ++hh) { float* d = qh.data() + (t * kHeads + hh) * kHd; memcpy(d, qg.data() + t * QW + hh * 2 * kHd, sizeof(float) * kHd); norm_rope(d, l.qn.data(), t); }
#pragma omp parallel for collapse(2) schedule(static)
    for (long t = 0; t < T; ++t) for (int g = 0; g < kKv; ++g) norm_rope(k.data() + t * KW + g * kHd, l.kn.data(), t);
    std::vector<float> att((size_t)T * kHeads * kHd); const float scale = 1.0f / std::sqrt((float)kHd);
#pragma omp parallel
    { std::vector<float> p(T);
#pragma omp for collapse(2) schedule(dynamic, 8)
      for (int hh = 0; hh < kHeads; ++hh) for (long t = 0; t < T; ++t) { const int g = hh / (kHeads / kKv); const float* q = qh.data() + (t * kHeads + hh) * kHd; float mx = -1e30f;
        for (long s = 0; s <= t; ++s) { p[s] = q35::dotf(q, k.data() + s * KW + g * kHd, kHd) * scale; mx = std::max(mx, p[s]); }
        double sum = 0; for (long s = 0; s <= t; ++s) { p[s] = std::exp(p[s] - mx); sum += p[s]; }
        float* o = att.data() + (t * kHeads + hh) * kHd; for (int i = 0; i < kHd; ++i) o[i] = 0;
        for (long s = 0; s <= t; ++s) { const float w = (float)(p[s] / sum); const float* vv = v.data() + s * KW + g * kHd;
#pragma omp simd
          for (int i = 0; i < kHd; ++i) o[i] += w * vv[i]; }
        const float* gate = qg.data() + t * QW + hh * 2 * kHd + kHd; for (int i = 0; i < kHd; ++i) o[i] *= q35::sigmoid(gate[i]); } }
    if (tap) tap(nm + ".gated", att.data(), T, (long)kHeads * kHd);
    { Tm t(t_lin); lin(l.o, att.data(), T, out); }
  }
};
}  // namespace mref
