// MAGI-2 Preview transformer: CPU reference forward (fp32 storage, double accumulation in dot products).
// Semantics ported from the fork comfy/ldm/magi2/model.py @ b7e50fb (see experiments C002, C025):
//  - hidden = 4 hyper-connection streams x 3072 (width 12288), fp32
//  - per layer: mHC logits (RMSNorm 12288 -> phi [12288,24]) -> branch input (sigmoid pre weights) -> branch ->
//    connect: streams_i = sum_j sinkhorn(res)_ij streams_j + 2*sigmoid(post)_i * branch_out
//  - attention: modality RMSNorm, sigmoid gate per head (linear_g, bf16), qkv (int8 ConvRot), per-head RMSNorm +
//    split-half partial RoPE (96 of 128 dims), one sink logit per head with zero value, per-modality out proj
//  - dense MLP (layers 0,1,38,39): up_gate -> interleaved SwiGLU7 -> down, per modality
//  - MoE (2..37): split_linear -> 12 heads x 256-wide slices, sigmoid router, top-6 on (score + bias), weights =
//    L1-normalised scores x 4.9, expert = gate/up 256->1280, SwiGLU7 pair, down 1280->256; merge_linear;
//    + shared expert + modality-specific shared expert (interleaved SwiGLU7)
// Quantised linears use stored INT8 ConvRot weights: activations are Hadamard-rotated per 256-group, which equals the
// fork's fp32 dequantise-and-unrotate path up to float rounding.
#pragma once
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "hadamard.hpp"
#include "quant.hpp"
#include "safetensors.hpp"

namespace mref::magi2 {

constexpr int HID = 3072, STREAMS = 4, WIDTH = HID * STREAMS, HEADS = 24, HDIM = 128, ROT = 96, BANDS = 16;
constexpr int MOE_HEADS = 12, MOE_HDIM = 256, EXPERTS = 256, TOPK = 6, DEXP = 1280, SINKHORN_IT = 20, TIME_CH = 64;
constexpr float ROUTE_SCALE = 4.9f, EPS = 1e-6f;
// Experiment hooks (default off): fake-quantise linear/expert inputs to INT8 per row after rotation (W8A8 emulation),
// and record top-k routing selections [layer][token][head][k].
inline int g_act_bits = 0;
inline std::vector<int>* g_route = nullptr;
inline std::vector<float>* g_margin = nullptr;  // [layer][token][head]: key(6th) - key(7th)
inline float bf16_round(float v) { uint32_t u; memcpy(&u, &v, 4); u += 0x7FFF + ((u >> 16) & 1); u &= 0xFFFF0000u; float r; memcpy(&r, &u, 4); return r; }
inline long g_prot_lo = -1, g_prot_hi = -1;  // token range [lo,hi) exempt from fake quantisation (precision lane)
// Same rounding as quantize_int8_rows (absmax/127, ties-to-even, clamp), applied per row, skipping protected tokens.
inline void fake_quant_rows(float* x, long rows, long K, long tok0 = 0, long rows_per_tok = 1) {
  if (g_act_bits != 8 && g_act_bits != 16) return;
  for (long r = 0; r < rows; ++r) { const long tok = tok0 + r / rows_per_tok; if (tok >= g_prot_lo && tok < g_prot_hi) continue; float* row = x + r * K;
    if (g_act_bits == 16) { for (long k = 0; k < K; ++k) row[k] = bf16_round(row[k]); continue; }
    float am = 0; for (long k = 0; k < K; ++k) am = std::max(am, std::fabs(row[k])); const float sc = std::max(am / 127.0f, 1e-30f);
    for (long k = 0; k < K; ++k) row[k] = (float)q8(row[k] / sc) * sc; } }
inline bool multimodal(int L) { return L == 0 || L == 1 || L == 38 || L == 39; }

struct Groups { long n[3]; long total() const { return n[0] + n[1] + n[2]; } };

// ---------------------------------------------------------------- weights
struct QLin {  // INT8 ConvRot linear (or one expert bank of them): q [E][N][K], scale [E][N]
  const int8_t* q = nullptr; const float* s = nullptr; long E = 1, N = 0, K = 0; int group = 0;
};
struct Weights {
  Checkpoint& ck;
  explicit Weights(Checkpoint& c) : ck(c) {}
  std::vector<float> f32(const std::string& n) {
    auto& t = ck.get(n); std::vector<float> v(t.numel());
    if (t.dtype == "F32") memcpy(v.data(), t.data, t.bytes);
    else if (t.dtype == "BF16") { auto p = (const uint16_t*)t.data; for (size_t i = 0; i < v.size(); ++i) { uint32_t u = (uint32_t)p[i] << 16; memcpy(&v[i], &u, 4); } }
    else throw std::runtime_error("f32(): unsupported dtype " + t.dtype + " for " + n);
    return v; }
  QLin qlin(const std::string& base) {
    auto& w = ck.get(base + ".weight"); auto& s = ck.get(base + ".weight_scale"); auto& cq = ck.get(base + ".comfy_quant");
    std::string meta((const char*)cq.data, cq.bytes);
    if (w.dtype != "I8" || s.dtype != "F32") throw std::runtime_error("qlin dtype " + base);
    if (meta.find("\"convrot\": true") == std::string::npos) throw std::runtime_error("expected convrot: " + base);
    QLin L; L.q = (const int8_t*)w.data; L.s = (const float*)s.data; L.group = 256;
    auto gp = meta.find("convrot_groupsize\": "); if (gp != std::string::npos) L.group = atoi(meta.c_str() + gp + 20);
    if (w.shape.size() == 3) { L.E = w.shape[0]; L.N = w.shape[1]; L.K = w.shape[2]; } else { L.N = w.shape[0]; L.K = w.shape[1]; }
    if (s.numel() != L.E * L.N) throw std::runtime_error("scale shape " + base);
    return L; }
};

// ---------------------------------------------------------------- primitives
inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
// y[M,N] = rot(x)[M,K] * q^T * s   (one expert e of a bank)
inline void qlin_fwd(const QLin& L, const float* x, long M, float* y, long e = 0, long tok0 = 0) {
  const long N = L.N, K = L.K; std::vector<float> xr(x, x + M * K); if (L.group) hadamard_rows(xr.data(), M, K, L.group); fake_quant_rows(xr.data(), M, K, tok0);
  const int8_t* qb = L.q + e * N * K; const float* sb = L.s + e * N;
#pragma omp parallel for collapse(2) schedule(static)
  for (long m = 0; m < M; ++m) for (long n = 0; n < N; ++n) {
    const float* a = xr.data() + m * K; const int8_t* q = qb + n * K; double acc = 0; for (long k = 0; k < K; ++k) acc += (double)a[k] * q[k];
    y[m * N + n] = (float)(acc * sb[n]); }
}
// y[M,N] = x W^T (+ b), W fp32 [N,K]
inline void flin_fwd(const std::vector<float>& W, const float* b, long N, long K, const float* x, long M, float* y) {
#pragma omp parallel for collapse(2) schedule(static)
  for (long m = 0; m < M; ++m) for (long n = 0; n < N; ++n) {
    const float* a = x + m * K; const float* w = W.data() + n * K; double acc = 0; for (long k = 0; k < K; ++k) acc += (double)a[k] * w[k];
    y[m * N + n] = (float)(acc + (b ? b[n] : 0.0)); }
}
// RMSNorm over rows of length dim with scale = weight + 1 (per modality chunk of weight), torch F.rms_norm semantics.
inline void rmsnorm_mod(const float* x, long M, long dim, const std::vector<float>& weight, const Groups* g, float* y) {
  const long nmod = (long)weight.size() / dim;
  auto mod_of = [&](long m) { if (nmod == 1) return 0L; return m < g->n[0] ? 0L : (m < g->n[0] + g->n[1] ? 1L : 2L); };
#pragma omp parallel for schedule(static)
  for (long m = 0; m < M; ++m) { const float* a = x + m * dim; double ss = 0; for (long k = 0; k < dim; ++k) ss += (double)a[k] * a[k];
    float r = 1.0f / std::sqrt((float)(ss / dim) + EPS); const float* w = weight.data() + mod_of(m) * dim;
    for (long k = 0; k < dim; ++k) y[m * dim + k] = a[k] * r * (w[k] + 1.0f); }
}
inline float swiglu7(float g, float u) { g = std::min(g, 7.0f); u = std::min(std::max(u, -7.0f), 7.0f) + 1.0f; return g * sigm(1.702f * g) * u; }

// ---------------------------------------------------------------- positions
struct Rope { long N = 0; std::vector<float> cs, sn; };  // [N][48]
// Token layout of one sample: [clip video, reference-image patches | audio | prompt text, one special token per reference].
// refs: latent (h, w) of each reference image. Lt counts the prompt tokens only.
struct Layout { long T, Hh, Ww, La, Lt; std::vector<std::pair<long, long>> refs = {};
  long clip() const { return T * Hh * Ww; } long ref_rows() const { long n = 0; for (auto& r : refs) n += r.first * r.second; return n; }
  Groups groups() const { return {{clip() + ref_rows(), La, Lt + (long)refs.size()}}; } long tokens() const { return clip() + ref_rows() + La + Lt + (long)refs.size(); } };
// Reference conditioning: rows = normalised Wan 2.2 latents of the images, token-major [ref_rows][48]; tokens = the prompt
// features averaged over each "<Figure k>" span, [refs][5120]. Same for the conditional and the unconditional pass.
struct Refs { std::vector<float> rows, tokens; };
// ref_latent_<k> ([..,48,1,h,w] channel-major) from `f`, ref_token_<k> ([5120]) from `ftok` (the latents come from the
// image encoder, the tokens from the text encoder run on the same job's prompt); fills lay.refs.
inline Refs load_refs(SafetensorsFile& f, SafetensorsFile& ftok, Layout& lay, const std::string& prefix = "") { Refs r; lay.refs.clear();
  for (int k = 0;; ++k) { auto it = f.tensors.find(prefix + "ref_latent_" + std::to_string(k)); if (it == f.tensors.end()) break; auto& t = it->second; auto& tk = ftok.tensors.at(prefix + "ref_token_" + std::to_string(k));
    const long h = t.shape[t.shape.size() - 2], w = t.shape[t.shape.size() - 1], n = h * w; if (t.numel() != 48 * n || tk.numel() != 5120 || t.dtype != "F32" || tk.dtype != "F32") throw std::runtime_error("bad reference tensors");
    const float* d = (const float*)t.data; const size_t o = r.rows.size(); r.rows.resize(o + n * 48); for (long i = 0; i < n; ++i) for (int c = 0; c < 48; ++c) r.rows[o + i * 48 + c] = d[c * n + i];
    r.tokens.insert(r.tokens.end(), (const float*)tk.data, (const float*)tk.data + 5120); lay.refs.emplace_back(h, w); }
  return r; }
inline Refs load_refs(SafetensorsFile& f, Layout& lay, const std::string& prefix = "") { return load_refs(f, f, lay, prefix); }
inline Rope make_rope(const Layout& lay, const std::vector<float>& bands) {
  Rope R; R.N = lay.tokens(); R.cs.resize(R.N * 48); R.sn.resize(R.N * 48); long n = 0;
  auto put = [&](float x0, float x1, float x2, float s0, float s1, float s2, float r0, float r1, float r2) {
    float xyz[3] = {x0, x1, x2}, sz[3] = {s0, s1, s2}, rf[3] = {r0, r1, r2};
    for (int a = 0; a < 3; ++a) { float sc = (rf[a] == 1 && sz[a] == 1) ? 1.0f : (rf[a] - 1) / (sz[a] - 1); float c = a == 0 ? 0.0f : (sz[a] - 1) / 2;
      for (int b = 0; b < BANDS; ++b) { float p = (xyz[a] - c) * sc * bands[b]; R.cs[n * 48 + a * BANDS + b] = std::cos(p); R.sn[n * 48 + a * BANDS + b] = std::sin(p); } }
    ++n; };
  for (long t = 0; t < lay.T; ++t) for (long h = 0; h < lay.Hh; ++h) for (long w = 0; w < lay.Ww; ++w) put(t, h, w, lay.T, lay.Hh, lay.Ww, lay.T, lay.Hh, lay.Ww);
  // reference images sit past the clip on the time axis (T + 2 + index), each a 1 x h x w grid of its own
  for (size_t k = 0; k < lay.refs.size(); ++k) { const long rh = lay.refs[k].first, rw = lay.refs[k].second; for (long h = 0; h < rh; ++h) for (long w = 0; w < rw; ++w) put(lay.T + 2 + (long)k, h, w, 1, rh, rw, 1, rh, rw); }
  for (long i = 0; i < lay.La; ++i) put(i, 0, 0, lay.La, 1, 1, (lay.La - 1) / 8 + 1, 1, 1);
  for (long i = 0; i < lay.Lt; ++i) put(i - lay.Lt, 0, 0, lay.Lt, 1, 1, 1, 1, 1);
  for (size_t k = 0; k < lay.refs.size(); ++k) { const long rh = lay.refs[k].first, rw = lay.refs[k].second; put(lay.T + 2 + (long)k, -1, -1, 1, rh, rw, 1, rh, rw); }
  return R; }

// ---------------------------------------------------------------- layer
struct LayerW {
  int idx; bool mm; std::vector<float> attn_pre, q_norm, k_norm, sinks, mlp_pre, mhc_norm; std::vector<std::vector<float>> lin_g;
  std::vector<QLin> qkv, proj; float a_pre[2], a_post[2], a_res[2]; std::vector<float> b_pre[2], b_post[2], b_res[2], phi[2];
  std::vector<QLin> up_gate, down;                                                   // dense MLP (per modality)
  QLin split, merge, gate_bank, up_bank, down_bank, sh_fc1, sh_fc2; std::vector<QLin> ms_fc1, ms_fc2; std::vector<float> router_w, router_b;  // MoE
};
inline LayerW load_layer(Weights& W, int L) {
  LayerW l; l.idx = L; l.mm = multimodal(L); const std::string p = "block.layers." + std::to_string(L) + ".";
  auto mods = [&](const std::string& b, auto f) { if (l.mm) for (int m = 0; m < 3; ++m) f(b + "." + std::to_string(m)); else f(b); };
  l.attn_pre = W.f32(p + "attention.pre_norm.weight"); l.q_norm = W.f32(p + "attention.q_norm.weight"); l.k_norm = W.f32(p + "attention.k_norm.weight"); l.sinks = W.f32(p + "attention.sinks");
  mods(p + "attention.linear_g", [&](const std::string& n) { l.lin_g.push_back(W.f32(n + ".weight")); });
  mods(p + "attention.linear_qkv", [&](const std::string& n) { l.qkv.push_back(W.qlin(n)); });
  mods(p + "attention.linear_proj", [&](const std::string& n) { l.proj.push_back(W.qlin(n)); });
  l.mlp_pre = W.f32(p + "mlp.pre_norm.weight"); l.mhc_norm = W.f32(p + "mhc_norm.weight");
  const char* br[2] = {"attn", "mlp"};
  for (int b = 0; b < 2; ++b) { l.a_pre[b] = W.f32(p + "mhc_alpha_pre_" + br[b])[0]; l.a_post[b] = W.f32(p + "mhc_alpha_post_" + br[b])[0]; l.a_res[b] = W.f32(p + "mhc_alpha_res_" + br[b])[0];
    l.b_pre[b] = W.f32(p + "mhc_bias_pre_" + br[b]); l.b_post[b] = W.f32(p + "mhc_bias_post_" + br[b]); l.b_res[b] = W.f32(p + "mhc_bias_res_" + br[b]); l.phi[b] = W.f32(p + "mhc_phi_fused_" + br[b]); }
  if (l.mm) { mods(p + "mlp.up_gate_proj", [&](const std::string& n) { l.up_gate.push_back(W.qlin(n)); }); mods(p + "mlp.down_proj", [&](const std::string& n) { l.down.push_back(W.qlin(n)); }); }
  else {
    l.split = W.qlin(p + "mlp.split_linear"); l.merge = W.qlin(p + "mlp.merge_linear");
    l.gate_bank = W.qlin(p + "mlp.moe_mlp.gate_proj"); l.up_bank = W.qlin(p + "mlp.moe_mlp.up_proj"); l.down_bank = W.qlin(p + "mlp.moe_mlp.down_proj");
    l.router_w = W.f32(p + "mlp.moe_mlp.router.weight"); l.router_b = W.f32(p + "mlp.moe_mlp.router.bias");
    l.sh_fc1 = W.qlin(p + "mlp.shared_expert_fc1"); l.sh_fc2 = W.qlin(p + "mlp.shared_expert_fc2");
    for (int m = 0; m < 3; ++m) { l.ms_fc1.push_back(W.qlin(p + "mlp.modality_specific_shared_expert_fc1." + std::to_string(m))); l.ms_fc2.push_back(W.qlin(p + "mlp.modality_specific_shared_expert_fc2." + std::to_string(m))); } }
  return l; }

// apply a single linear or one per modality over the token groups
inline void mod_qlin(const std::vector<QLin>& Ls, const float* x, long M, const Groups& g, float* y) {
  if (Ls.size() == 1) { qlin_fwd(Ls[0], x, M, y); return; }
  long off = 0; for (int m = 0; m < 3; ++m) { if (g.n[m]) qlin_fwd(Ls[m], x + off * Ls[m].K, g.n[m], y + off * Ls[m].N, 0, off); off += g.n[m]; } }

inline void attention(const LayerW& l, const float* xin, long N, const Groups& g, const Rope& R, float* out) {
  std::vector<float> xn(N * HID); rmsnorm_mod(xin, N, HID, l.attn_pre, &g, xn.data());
  std::vector<float> gates(N * HEADS);
  { long off = 0; for (size_t m = 0; m < l.lin_g.size(); ++m) { long cnt = l.lin_g.size() == 1 ? N : g.n[m]; if (cnt) flin_fwd(l.lin_g[m], nullptr, HEADS, HID, xn.data() + off * HID, cnt, gates.data() + off * HEADS); off += cnt; } }
  std::vector<float> qkv(N * 3 * HID); mod_qlin(l.qkv, xn.data(), N, g, qkv.data());
  std::vector<float> Q(N * HID), Kt(N * HID), V(N * HID);
  const long nmod = (long)l.q_norm.size() / HDIM;
  auto mod_of = [&](long n) { if (nmod == 1) return 0L; return n < g.n[0] ? 0L : (n < g.n[0] + g.n[1] ? 1L : 2L); };
#pragma omp parallel for collapse(2) schedule(static)
  for (long n = 0; n < N; ++n) for (int h = 0; h < HEADS; ++h) {
    for (int which = 0; which < 2; ++which) {
      const float* src = qkv.data() + n * 3 * HID + which * HID + h * HDIM; const float* w = (which ? l.k_norm : l.q_norm).data() + mod_of(n) * HDIM;
      double ss = 0; for (int d = 0; d < HDIM; ++d) ss += (double)src[d] * src[d]; float r = 1.0f / std::sqrt((float)(ss / HDIM) + EPS);
      float t[HDIM]; for (int d = 0; d < HDIM; ++d) t[d] = src[d] * r * (w[d] + 1.0f);
      float* dst = (which ? Kt : Q).data() + n * HID + h * HDIM;
      for (int f = 0; f < ROT / 2; ++f) { float c = R.cs[n * 48 + f], s = R.sn[n * 48 + f], a = t[f], b = t[f + ROT / 2]; dst[f] = a * c - b * s; dst[f + ROT / 2] = b * c + a * s; }
      for (int d = ROT; d < HDIM; ++d) dst[d] = t[d]; }
    memcpy(V.data() + n * HID + h * HDIM, qkv.data() + n * 3 * HID + 2 * HID + h * HDIM, HDIM * sizeof(float)); }
  std::vector<float> att(N * HID); const double scale = 1.0 / std::sqrt((double)HDIM);
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
  for (int h = 0; h < HEADS; ++h) for (long i = 0; i < N; ++i) {
    std::vector<double> sc(N + 1); double mx = l.sinks[h]; const float* qi = Q.data() + i * HID + h * HDIM;
    for (long j = 0; j < N; ++j) { const float* kj = Kt.data() + j * HID + h * HDIM; double d = 0; for (int e = 0; e < HDIM; ++e) d += (double)qi[e] * kj[e]; sc[j] = d * scale; mx = std::max(mx, sc[j]); }
    sc[N] = l.sinks[h]; double den = 0; for (long j = 0; j <= N; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
    double o[HDIM] = {0}; for (long j = 0; j < N; ++j) { const float* vj = V.data() + j * HID + h * HDIM; for (int e = 0; e < HDIM; ++e) o[e] += sc[j] * vj[e]; }
    const float gate = sigm(gates[i * HEADS + h]); float* dst = att.data() + i * HID + h * HDIM;
    for (int e = 0; e < HDIM; ++e) dst[e] = (float)(o[e] / den) * gate; }
  mod_qlin(l.proj, att.data(), N, g, out);
}

inline void dense_mlp(const LayerW& l, const float* xin, long N, const Groups& g, float* out) {
  std::vector<float> xn(N * HID); rmsnorm_mod(xin, N, HID, l.mlp_pre, &g, xn.data());
  const long I2 = l.up_gate[0].N, I = I2 / 2; std::vector<float> ug(N * I2), act(N * I);
  mod_qlin(l.up_gate, xn.data(), N, g, ug.data());
#pragma omp parallel for schedule(static)
  for (long n = 0; n < N; ++n) for (long i = 0; i < I; ++i) act[n * I + i] = swiglu7(ug[n * I2 + 2 * i], ug[n * I2 + 2 * i + 1]);
  mod_qlin(l.down, act.data(), N, g, out);
}

inline void moe_mlp(const LayerW& l, const float* xin, long N, const Groups& g, float* out) {
  std::vector<float> xn(N * HID); rmsnorm_mod(xin, N, HID, l.mlp_pre, &g, xn.data());
  std::vector<float> moe_in(N * HID), moe_out(N * HID, 0.0f); qlin_fwd(l.split, xn.data(), N, moe_in.data());
  // routing + experts, token-parallel
  std::vector<float> rot_in(moe_in); hadamard_rows(rot_in.data(), N * MOE_HEADS, MOE_HDIM, l.gate_bank.group);  // rotate each 256 slice
  fake_quant_rows(rot_in.data(), N * MOE_HEADS, MOE_HDIM, 0, MOE_HEADS);
#pragma omp parallel for collapse(2) schedule(dynamic, 8)
  for (long n = 0; n < N; ++n) for (int h = 0; h < MOE_HEADS; ++h) {
    const float* xh = moe_in.data() + n * HID + h * MOE_HDIM; const float* xr = rot_in.data() + n * HID + h * MOE_HDIM;
    float score[EXPERTS], key[EXPERTS];
    for (int e = 0; e < EXPERTS; ++e) { const float* w = l.router_w.data() + (long)(h * EXPERTS + e) * MOE_HDIM; double d = 0; for (int k = 0; k < MOE_HDIM; ++k) d += (double)xh[k] * w[k];
      score[e] = sigm((float)d); key[e] = score[e] + l.router_b[h * EXPERTS + e]; }
    int sel[TOPK]; bool used[EXPERTS] = {false};
    for (int t = 0; t < TOPK; ++t) { int b = -1; for (int e = 0; e < EXPERTS; ++e) if (!used[e] && (b < 0 || key[e] > key[b])) b = e; sel[t] = b; used[b] = true; }
    if (g_route) for (int t = 0; t < TOPK; ++t) (*g_route)[((l.idx * N + n) * MOE_HEADS + h) * TOPK + t] = sel[t];
    if (g_margin) { float k7 = -1e30f; for (int e = 0; e < EXPERTS; ++e) if (!used[e]) k7 = std::max(k7, key[e]); (*g_margin)[(l.idx * N + n) * MOE_HEADS + h] = key[sel[TOPK - 1]] - k7; }
    double ssum = 0; for (int t = 0; t < TOPK; ++t) ssum += score[sel[t]];
    double acc[MOE_HDIM] = {0};
    for (int t = 0; t < TOPK; ++t) {
      const long ge = h * EXPERTS + sel[t]; const float prob = (float)(score[sel[t]] / std::max(ssum, 1e-12)) * ROUTE_SCALE;
      float hid[DEXP];
      for (int o = 0; o < DEXP; ++o) { const int8_t* qg = l.gate_bank.q + (ge * DEXP + o) * MOE_HDIM; const int8_t* qu = l.up_bank.q + (ge * DEXP + o) * MOE_HDIM;
        double dg = 0, du = 0; for (int k = 0; k < MOE_HDIM; ++k) { dg += (double)xr[k] * qg[k]; du += (double)xr[k] * qu[k]; }
        hid[o] = swiglu7((float)(dg * l.gate_bank.s[ge * DEXP + o]), (float)(du * l.up_bank.s[ge * DEXP + o])); }
      hadamard_rows(hid, 1, DEXP, l.down_bank.group); fake_quant_rows(hid, 1, DEXP, n);
      for (int o = 0; o < MOE_HDIM; ++o) { const int8_t* qd = l.down_bank.q + (ge * MOE_HDIM + o) * DEXP; double d = 0; for (int k = 0; k < DEXP; ++k) d += (double)hid[k] * qd[k];
        acc[o] += (double)((float)(d * l.down_bank.s[ge * MOE_HDIM + o]) * prob); } }
    for (int o = 0; o < MOE_HDIM; ++o) moe_out[n * HID + h * MOE_HDIM + o] = (float)acc[o]; }
  std::vector<float> routed(N * HID); qlin_fwd(l.merge, moe_out.data(), N, routed.data());
  // shared + modality-specific shared experts
  const long S2 = l.sh_fc1.N, S = S2 / 2; std::vector<float> h1(N * S2), a1(N * S), sh(N * HID), sp(N * HID);
  qlin_fwd(l.sh_fc1, xn.data(), N, h1.data());
  for (long n = 0; n < N; ++n) for (long i = 0; i < S; ++i) a1[n * S + i] = swiglu7(h1[n * S2 + 2 * i], h1[n * S2 + 2 * i + 1]);
  qlin_fwd(l.sh_fc2, a1.data(), N, sh.data());
  mod_qlin(l.ms_fc1, xn.data(), N, g, h1.data());
  for (long n = 0; n < N; ++n) for (long i = 0; i < S; ++i) a1[n * S + i] = swiglu7(h1[n * S2 + 2 * i], h1[n * S2 + 2 * i + 1]);
  mod_qlin(l.ms_fc2, a1.data(), N, g, sp.data());
  for (long i = 0; i < N * HID; ++i) out[i] = routed[i] + (sh[i] + sp[i]);
}

// mHC logits [N,24] = RMSNorm(x, 12288) @ phi
inline void mhc_logits(const LayerW& l, int b, const float* x, long N, const Groups& g, float* lg) {
  std::vector<float> xn(N * WIDTH); rmsnorm_mod(x, N, WIDTH, l.mhc_norm, &g, xn.data());
  const float* phi = l.phi[b].data();
#pragma omp parallel for schedule(static)
  for (long n = 0; n < N; ++n) { double a[24] = {0}; const float* r = xn.data() + n * WIDTH; for (long k = 0; k < WIDTH; ++k) { const float* p = phi + k * 24; for (int c = 0; c < 24; ++c) a[c] += (double)r[k] * p[c]; }
    for (int c = 0; c < 24; ++c) lg[n * 24 + c] = (float)a[c]; }
}
inline void layer_forward(const LayerW& l, std::vector<float>& x /*[N,12288] in/out*/, long N, const Groups& g, const Rope& R) {
  const float ms = 1.0f / std::sqrt((float)WIDTH); std::vector<float> lg(N * 24), bin(N * HID), bout(N * HID);
  for (int b = 0; b < 2; ++b) {
    mhc_logits(l, b, x.data(), N, g, lg.data());
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) { float w[STREAMS]; for (int s = 0; s < STREAMS; ++s) w[s] = sigm(l.a_pre[b] * ms * lg[n * 24 + s] + l.b_pre[b][s]);
      for (int c = 0; c < HID; ++c) { float a = 0; for (int s = 0; s < STREAMS; ++s) a += w[s] * x[n * WIDTH + s * HID + c]; bin[n * HID + c] = a; } }
    if (b == 0) attention(l, bin.data(), N, g, R, bout.data()); else if (l.mm) dense_mlp(l, bin.data(), N, g, bout.data()); else moe_mlp(l, bin.data(), N, g, bout.data());
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) {
      float post[STREAMS], M[STREAMS][STREAMS], mx = -1e30f;
      for (int s = 0; s < STREAMS; ++s) post[s] = 2.0f * sigm(l.a_post[b] * ms * lg[n * 24 + 4 + s] + l.b_post[b][s]);
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { M[i][j] = l.a_res[b] * ms * lg[n * 24 + 8 + i * 4 + j] + l.b_res[b][i * 4 + j]; mx = std::max(mx, M[i][j]); }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = std::exp(M[i][j] - mx);
      for (int it = 0; it < SINKHORN_IT; ++it) {
        for (int j = 0; j < 4; ++j) { float cs = 0; for (int i = 0; i < 4; ++i) cs += M[i][j]; for (int i = 0; i < 4; ++i) M[i][j] /= (cs + 1e-12f); }
        for (int i = 0; i < 4; ++i) { float rs = 0; for (int j = 0; j < 4; ++j) rs += M[i][j]; for (int j = 0; j < 4; ++j) M[i][j] /= (rs + 1e-12f); } }
      float* row = x.data() + n * WIDTH; std::vector<float> nw(WIDTH);
      for (int i = 0; i < 4; ++i) for (int c = 0; c < HID; ++c) { float a = 0; for (int j = 0; j < 4; ++j) a += M[i][j] * row[j * HID + c]; nw[i * HID + c] = a + post[i] * bout[n * HID + c]; }
      memcpy(row, nw.data(), WIDTH * sizeof(float)); } }
}

// ---------------------------------------------------------------- adapters
struct Adapters { std::vector<float> vw, vb, aw, ab, tw, tb, bands, nv, na, lv, la; };
inline Adapters load_adapters(Weights& W) {
  Adapters a; a.vw = W.f32("pre_adapter.video_embedder.weight"); a.vb = W.f32("pre_adapter.video_embedder.bias"); a.aw = W.f32("pre_adapter.audio_embedder.weight"); a.ab = W.f32("pre_adapter.audio_embedder.bias");
  a.tw = W.f32("pre_adapter.text_embedder.weight"); a.tb = W.f32("pre_adapter.text_embedder.bias"); a.bands = W.f32("pre_adapter.rope.bands");
  a.nv = W.f32("post_adapter.final_norm_video.weight"); a.na = W.f32("post_adapter.final_norm_audio.weight"); a.lv = W.f32("post_adapter.final_linear_video.weight"); a.la = W.f32("post_adapter.final_linear_audio.weight");
  return a; }
// video [48][T][H][W], audio [64][La], text [Lt][5120], sigma*1000 timestep -> hidden [N][12288]
inline std::vector<float> pre_adapter(const Adapters& A, const Layout& lay, const float* video, const float* audio, const float* text, float timestep, const Refs* refs = nullptr) {
  const long Nc = lay.clip(), Nr = lay.ref_rows(), Nv = Nc + Nr, nref = (long)lay.refs.size(), N = lay.tokens(); std::vector<float> h(N * WIDTH), vin(Nc * 48), ain(lay.La * 64);
  if (nref && (!refs || (long)refs->rows.size() != Nr * 48 || (long)refs->tokens.size() != nref * 5120)) throw std::runtime_error("layout has references but no matching data");
  for (long tok = 0; tok < Nc; ++tok) for (int c = 0; c < 48; ++c) vin[tok * 48 + c] = video[c * Nc + tok];
  for (long i = 0; i < lay.La; ++i) for (int c = 0; c < 64; ++c) ain[i * 64 + c] = audio[c * lay.La + i];
  flin_fwd(A.vw, A.vb.data(), WIDTH, 48, vin.data(), Nc, h.data());
  if (Nr) flin_fwd(A.vw, A.vb.data(), WIDTH, 48, refs->rows.data(), Nr, h.data() + Nc * WIDTH);
  flin_fwd(A.aw, A.ab.data(), WIDTH, 64, ain.data(), lay.La, h.data() + Nv * WIDTH);
  flin_fwd(A.tw, A.tb.data(), WIDTH, 5120, text, lay.Lt, h.data() + (Nv + lay.La) * WIDTH);
  if (nref) flin_fwd(A.tw, A.tb.data(), WIDTH, 5120, refs->tokens.data(), nref, h.data() + (Nv + lay.La + lay.Lt) * WIDTH);
  const float t = (float)(std::trunc((double)timestep) / 1000.0), pos = t * 1000.0f;
  for (long n = 0; n < N; ++n) { const float p = (n < Nc || (n >= Nv && n < Nv + lay.La)) ? pos : 0.0f;  // references and text are clean: time 0
    for (int i = 0; i < TIME_CH / 2; ++i) { float f = std::exp(-std::log(10000.0f) * (float)i / (TIME_CH / 2)), arg = p * f; h[n * WIDTH + i] = std::cos(arg); h[n * WIDTH + TIME_CH / 2 + i] = std::sin(arg); } }
  return h; }
inline void post_adapter(const Adapters& A, const Layout& lay, const std::vector<float>& h, std::vector<float>& vout /*[48][Nv]*/, std::vector<float>& aout /*[64][La]*/) {
  const long Nv = lay.clip(), a0 = lay.groups().n[0]; std::vector<float> xn(std::max(Nv, lay.La) * WIDTH), y(std::max(Nv, lay.La) * 64);
  rmsnorm_mod(h.data(), Nv, WIDTH, A.nv, nullptr, xn.data()); flin_fwd(A.lv, nullptr, 48, WIDTH, xn.data(), Nv, y.data());
  vout.assign(48 * Nv, 0); for (long tok = 0; tok < Nv; ++tok) for (int c = 0; c < 48; ++c) vout[c * Nv + tok] = y[tok * 48 + c];
  rmsnorm_mod(h.data() + a0 * WIDTH, lay.La, WIDTH, A.na, nullptr, xn.data()); flin_fwd(A.la, nullptr, 64, WIDTH, xn.data(), lay.La, y.data());
  aout.assign(64 * lay.La, 0); for (long i = 0; i < lay.La; ++i) for (int c = 0; c < 64; ++c) aout[c * lay.La + i] = y[i * 64 + c];
}
}  // namespace mref::magi2
