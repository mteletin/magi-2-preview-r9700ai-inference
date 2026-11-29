// MAGI-2 refiner (the 1080p stage): CPU reference forward in fp32.
// Semantics from the fork comfy/ldm/magi2/refiner.py @ b7e50fb and SandAI's refiner_data_proxy.py (docs-cache/sandai-src):
//  - plain residual transformer, 30 layers, width 4096, no hyper-connections, sinks, experts or timestep input
//  - tokens: [video (t, h, w raster) | text]; no audio tokens in the shipping configuration (audio_noise_scale -1)
//  - layer: h += proj(gate * attention(norm(h)));  h += down(SwiGLU7(up_gate(norm(h))))
//  - attention: 32 query heads over 8 key/value heads (query head h reads key/value head h / 4), per-head RMSNorm of q and k,
//    split-half RoPE on the first 96 of 128 dims, sigmoid gate per (token, query head)
//  - window: the video grid is cut into blocks of 8x4x4 latent positions (edge blocks partial); a video query attends to the
//    video keys of the blocks within 2 blocks on every axis (clipped at the grid) and to every text key; a text query attends
//    to every key
//  - layers 0, 1, 28, 29 have separate weights per modality (video = 0, text = 2), the others share them
//  - quantised linears: stored INT8 ConvRot weights, activations Hadamard-rotated per group (256; 4 for down_proj, whose input
//    width 10920 is not a multiple of 256)
#pragma once
#include <omp.h>
#include <limits>
#include "magi2.hpp"
#include "qwen35.hpp"   // q35::gemm_i8w: products straight on the mapped INT8 weights
#include "sgemm_avx2.hpp"
#include "st_write.hpp"
#include "vexp.hpp"

namespace mref::refiner {
using magi2::EPS; using magi2::Groups; using magi2::Weights;
constexpr int HID = 4096, HQ = 32, HKV = 8, GQ = HQ / HKV, HDIM = 128, ROT = 96, NQKV = HID + 2 * HKV * HDIM, LAYERS = 30;
constexpr int BLK[3] = {8, 4, 4}, RAD[3] = {2, 2, 2};
inline bool multimodal(int L) { return L == 0 || L == 1 || L == 28 || L == 29; }

struct Layout { long T, H, W, Lt; long video() const { return T * H * W; } long tokens() const { return video() + Lt; }
  Groups groups() const { return {{video(), 0, Lt}}; } magi2::Layout m2() const { return magi2::Layout{T, H, W, 0, Lt}; } };

// Block grid of the window attention.
struct Blocks { long dim[3], nb[3];
  Blocks(long t, long h, long w) : dim{t, h, w} { for (int a = 0; a < 3; ++a) nb[a] = (dim[a] + BLK[a] - 1) / BLK[a]; }
  long count() const { return nb[0] * nb[1] * nb[2]; }
  long id(long bt, long bh, long bw) const { return (bt * nb[1] + bh) * nb[2] + bw; }
  void coord(long b, long c[3]) const { c[2] = b % nb[2]; c[1] = (b / nb[2]) % nb[1]; c[0] = b / (nb[1] * nb[2]); }
  // raster token indices of block b, in (t, h, w) order
  std::vector<int> tokens(long b) const { long c[3]; coord(b, c); std::vector<int> v;
    for (long t = c[0] * BLK[0]; t < std::min(dim[0], (c[0] + 1) * BLK[0]); ++t) for (long h = c[1] * BLK[1]; h < std::min(dim[1], (c[1] + 1) * BLK[1]); ++h)
      for (long w = c[2] * BLK[2]; w < std::min(dim[2], (c[2] + 1) * BLK[2]); ++w) v.push_back((int)((t * dim[1] + h) * dim[2] + w));
    return v; }
  // blocks within the radius of block b, clipped at the grid, in ascending (t, h, w) block order
  std::vector<int> window(long b) const { long c[3]; coord(b, c); std::vector<int> v;
    for (long t = std::max(0L, c[0] - RAD[0]); t <= std::min(nb[0] - 1, c[0] + RAD[0]); ++t) for (long h = std::max(0L, c[1] - RAD[1]); h <= std::min(nb[1] - 1, c[1] + RAD[1]); ++h)
      for (long w = std::max(0L, c[2] - RAD[2]); w <= std::min(nb[2] - 1, c[2] + RAD[2]); ++w) v.push_back((int)id(t, h, w));
    return v; } };

struct LayerW { int idx = 0; bool mm = false; std::vector<float> attn_pre, q_norm, k_norm, mlp_pre; std::vector<std::vector<float>> lin_g; std::vector<Q35Lin> qkv, proj, up_gate, down; };
struct Adapters { std::vector<float> vw, vb, tw, tb, bands, nv, lv; };
inline Q35Lin qlin(Weights& W, const std::string& n) { const magi2::QLin q = W.qlin(n); if (q.E != 1) throw std::runtime_error("unexpected bank: " + n); Q35Lin L; L.q = q.q; L.s = q.s; L.N = q.N; L.K = q.K; L.group = q.group; L.name = n; return L; }
inline LayerW load_layer(Weights& W, int L) { LayerW l; l.idx = L; l.mm = multimodal(L); const std::string p = "block.layers." + std::to_string(L) + ".";
  auto mods = [&](const std::string& b, auto f) { if (l.mm) for (int m = 0; m < 3; ++m) f(b + "." + std::to_string(m)); else f(b); };
  l.attn_pre = W.f32(p + "attention.pre_norm.weight"); l.q_norm = W.f32(p + "attention.q_norm.weight"); l.k_norm = W.f32(p + "attention.k_norm.weight"); l.mlp_pre = W.f32(p + "mlp.pre_norm.weight");
  mods(p + "attention.linear_g", [&](const std::string& n) { l.lin_g.push_back(W.f32(n + ".weight")); });
  mods(p + "attention.linear_qkv", [&](const std::string& n) { l.qkv.push_back(qlin(W, n)); }); mods(p + "attention.linear_proj", [&](const std::string& n) { l.proj.push_back(qlin(W, n)); });
  mods(p + "mlp.up_gate_proj", [&](const std::string& n) { l.up_gate.push_back(qlin(W, n)); }); mods(p + "mlp.down_proj", [&](const std::string& n) { l.down.push_back(qlin(W, n)); });
  if (l.qkv[0].N != NQKV || l.qkv[0].K != HID || l.proj[0].N != HID || l.up_gate[0].K != HID || l.down[0].N != HID || l.up_gate[0].N != 2 * l.down[0].K) throw std::runtime_error("refiner layer shapes");
  return l; }
inline Adapters load_adapters(Weights& W) { Adapters a; a.vw = W.f32("pre_adapter.video_embedder.weight"); a.vb = W.f32("pre_adapter.video_embedder.bias"); a.tw = W.f32("pre_adapter.text_embedder.weight"); a.tb = W.f32("pre_adapter.text_embedder.bias");
  a.bands = W.f32("pre_adapter.rope.bands"); a.nv = W.f32("post_adapter.final_norm_video.weight"); a.lv = W.f32("post_adapter.final_linear_video.weight"); return a; }

// y[M][N] = rotate(x) . q^T * s for the rows of each modality
inline void lin(const Q35Lin& L, const float* x, long M, float* y) { std::vector<float> xr(x, x + M * L.K); hadamard_rows(xr.data(), M, L.K, L.group); q35::gemm_i8w(xr.data(), M, L, y); }
inline void mod_lin(const std::vector<Q35Lin>& Ls, const float* x, long M, const Groups& g, float* y) {
  if (Ls.size() == 1) { lin(Ls[0], x, M, y); return; }
  long off = 0; for (int m = 0; m < 3; ++m) { if (g.n[m]) lin(Ls[m], x + off * Ls[m].K, g.n[m], y + off * Ls[m].N); off += g.n[m]; } }
// fp32 linear with a small output (gates, final projection): y[M][N] = x . W^T
inline void flin(const std::vector<float>& W, long N, long K, const float* x, long M, float* y) {
#pragma omp parallel for schedule(static)
  for (long m = 0; m < M; ++m) for (long n = 0; n < N; ++n) y[m * N + n] = q35::dotf(x + m * K, W.data() + n * K, K); }

// optional dump of every stage of one layer (validation of the GPU kernels)
inline StOut* g_ld = nullptr; inline int g_ld_layer = -1;
inline void ld(int layer, const char* name, std::vector<long> shape, const std::vector<float>& v) { if (g_ld && layer == g_ld_layer) g_ld->add(name, shape, v); }

// Q [N][32][128], K and V [N][8][128], gates [N][32] (pre-sigmoid) -> att [N][4096] (gated, before the output projection)
inline void window_attention(const Layout& lay, const float* Q, const float* K, const float* V, const float* gates, float* att) {
  const Blocks B(lay.T, lay.H, lay.W); const long Nv = lay.video(), N = lay.tokens(), nblk = B.count(), ntq = (N - Nv + 63) / 64; const float scale = 1.0f / std::sqrt((float)HDIM);
#pragma omp parallel
  { std::vector<int> qi, ki; std::vector<float> S, O(128 * HDIM), Qg, abuf; PackedB Kp, Vp;
#pragma omp for schedule(dynamic, 1)
    for (long u = 0; u < nblk + ntq; ++u) { ki.clear();
      if (u < nblk) { qi = B.tokens(u); for (int nbk : B.window(u)) { const std::vector<int> t = B.tokens(nbk); ki.insert(ki.end(), t.begin(), t.end()); } }
      else { qi.clear(); for (long t = Nv + (u - nblk) * 64; t < std::min(N, Nv + (u - nblk + 1) * 64); ++t) qi.push_back((int)t); for (long t = 0; t < Nv; ++t) ki.push_back((int)t); }
      for (long t = Nv; t < N; ++t) ki.push_back((int)t);   // every text key
      const long mq = (long)qi.size(), nk = (long)ki.size(); S.resize(mq * nk); O.resize(mq * HDIM); Qg.resize(mq * HDIM);
      for (int g = 0; g < HKV; ++g) {
        Kp.N = nk; Kp.K = HDIM; Kp.p.assign(Kp.panels() * HDIM * 16, 0.0f); Vp.N = HDIM; Vp.K = nk; Vp.p.assign(Vp.panels() * nk * 16, 0.0f);
        for (long j = 0; j < nk; ++j) { const float* ks = K + ((long)ki[j] * HKV + g) * HDIM; const float* vs = V + ((long)ki[j] * HKV + g) * HDIM; float* kd = Kp.p.data() + (j / 16) * HDIM * 16 + (j % 16);
          for (int d = 0; d < HDIM; ++d) { kd[d * 16] = ks[d]; Vp.p[(d / 16) * nk * 16 + j * 16 + (d % 16)] = vs[d]; } }
        for (int hh = 0; hh < GQ; ++hh) { const int h = g * GQ + hh;
          for (long i = 0; i < mq; ++i) memcpy(Qg.data() + i * HDIM, Q + ((long)qi[i] * HQ + h) * HDIM, HDIM * sizeof(float));
          sgemm_packed_st(Qg.data(), HDIM, mq, Kp, S.data(), nk, false, abuf);
          std::vector<double> den(mq);
          for (long i = 0; i < mq; ++i) { float* s = S.data() + i * nk; const float mx = max_scaled(s, nk, scale, -std::numeric_limits<float>::infinity()); den[i] = exp_scale_sum(s, nk, scale, mx); }
          sgemm_packed_st(S.data(), nk, mq, Vp, O.data(), HDIM, false, abuf);
          for (long i = 0; i < mq; ++i) { const float gt = magi2::sigm(gates[(long)qi[i] * HQ + h]) / (float)den[i]; float* dst = att + (long)qi[i] * HID + h * HDIM; for (int e = 0; e < HDIM; ++e) dst[e] = O[i * HDIM + e] * gt; } } } } }
}

struct Model { Weights W; std::vector<LayerW> L; Adapters A; double t_lin = 0, t_attn = 0;
  explicit Model(Checkpoint& ck) : W(ck) { for (int i = 0; i < LAYERS; ++i) L.push_back(refiner::load_layer(W, i)); A = refiner::load_adapters(W); }
  // video [48][T][H][W] (channel-major), text [Lt][5120] -> hidden [N][4096]
  std::vector<float> pre(const Layout& lay, const float* video, const float* text) const { const long Nv = lay.video(), N = lay.tokens(); std::vector<float> h(N * HID), vin(Nv * 48);
    for (long t = 0; t < Nv; ++t) for (int c = 0; c < 48; ++c) vin[t * 48 + c] = video[c * Nv + t];
    magi2::flin_fwd(A.vw, A.vb.data(), HID, 48, vin.data(), Nv, h.data()); magi2::flin_fwd(A.tw, A.tb.data(), HID, 5120, text, lay.Lt, h.data() + Nv * HID); return h; }
  // one layer in place; attn_out (optional) receives the projected attention branch
  void layer(int li, const Layout& lay, const magi2::Rope& R, std::vector<float>& h, std::vector<float>* attn_out = nullptr) { const LayerW& l = L[li]; const long N = lay.tokens(); const Groups g = lay.groups();
    auto now = [] { return omp_get_wtime(); }; double t0 = now();
    std::vector<float> xn(N * HID), gates(N * HQ), qkv(N * NQKV); magi2::rmsnorm_mod(h.data(), N, HID, l.attn_pre, &g, xn.data());
    { long off = 0; for (size_t m = 0; m < l.lin_g.size(); ++m) { const long cnt = l.lin_g.size() == 1 ? N : g.n[m]; if (cnt) flin(l.lin_g[m], HQ, HID, xn.data() + off * HID, cnt, gates.data() + off * HQ); off += cnt; } }
    mod_lin(l.qkv, xn.data(), N, g, qkv.data()); t_lin += now() - t0; t0 = now();
    std::vector<float> Q(N * HQ * HDIM), K(N * HKV * HDIM), V(N * HKV * HDIM); const long nmod = (long)l.q_norm.size() / HDIM;
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) { const long mod = nmod == 1 ? 0 : (n < g.n[0] ? 0 : 2); const float* row = qkv.data() + n * NQKV;
      for (int h2 = 0; h2 < HQ + HKV; ++h2) { const bool isk = h2 >= HQ; const float* src = row + h2 * HDIM; const float* w = (isk ? l.k_norm : l.q_norm).data() + mod * HDIM;
        double ss = 0; for (int d = 0; d < HDIM; ++d) ss += (double)src[d] * src[d]; const float r = 1.0f / std::sqrt((float)(ss / HDIM) + EPS); float t[HDIM]; for (int d = 0; d < HDIM; ++d) t[d] = src[d] * r * (w[d] + 1.0f);
        float* dst = isk ? K.data() + (n * HKV + (h2 - HQ)) * HDIM : Q.data() + (n * HQ + h2) * HDIM;
        for (int f = 0; f < ROT / 2; ++f) { const float c = R.cs[n * 48 + f], s = R.sn[n * 48 + f], a = t[f], b = t[f + ROT / 2]; dst[f] = a * c - b * s; dst[f + ROT / 2] = b * c + a * s; }
        for (int d = ROT; d < HDIM; ++d) dst[d] = t[d]; }
      memcpy(V.data() + n * HKV * HDIM, row + HID + HKV * HDIM, HKV * HDIM * sizeof(float)); }
    std::vector<float> att(N * HID), bo(N * HID); window_attention(lay, Q.data(), K.data(), V.data(), gates.data(), att.data()); t_attn += now() - t0; t0 = now();
    ld(li, "xn_attn", {N, HID}, xn); ld(li, "gates", {N, HQ}, gates); ld(li, "qkv", {N, NQKV}, qkv); ld(li, "Qn", {N, HID}, Q); ld(li, "Kn", {N, HKV * HDIM}, K); ld(li, "att", {N, HID}, att);
    mod_lin(l.proj, att.data(), N, g, bo.data()); if (attn_out) *attn_out = bo; ld(li, "attn_out", {N, HID}, bo);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N * HID; ++i) h[i] += bo[i];
    ld(li, "resid", {N, HID}, h);
    magi2::rmsnorm_mod(h.data(), N, HID, l.mlp_pre, &g, xn.data()); const long I2 = l.up_gate[0].N, I = I2 / 2; std::vector<float> ug(N * I2), act(N * I);
    mod_lin(l.up_gate, xn.data(), N, g, ug.data());
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) for (long i = 0; i < I; ++i) act[n * I + i] = magi2::swiglu7(ug[n * I2 + 2 * i], ug[n * I2 + 2 * i + 1]);
    ld(li, "xn_mlp", {N, HID}, xn); ld(li, "act", {N, I}, act);
    mod_lin(l.down, act.data(), N, g, bo.data()); ld(li, "mlp_out", {N, HID}, bo);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N * HID; ++i) h[i] += bo[i];
    t_lin += now() - t0; }
  // hidden -> video velocity [48][T][H][W]
  std::vector<float> post(const Layout& lay, const std::vector<float>& h) const { const long Nv = lay.video(); std::vector<float> xn(Nv * HID), y(Nv * 48), out(48 * Nv);
    magi2::rmsnorm_mod(h.data(), Nv, HID, A.nv, nullptr, xn.data()); flin(A.lv, 48, HID, xn.data(), Nv, y.data()); for (long t = 0; t < Nv; ++t) for (int c = 0; c < 48; ++c) out[c * Nv + t] = y[t * 48 + c]; return out; }
  template <class F> std::vector<float> forward(const Layout& lay, const float* video, const float* text, F after) { const magi2::Rope R = magi2::make_rope(lay.m2(), A.bands); std::vector<float> h = pre(lay, video, text), ao; after(-1, h, ao);
    for (int li = 0; li < LAYERS; ++li) { layer(li, lay, R, h, &ao); after(li, h, ao); } return post(lay, h); }
  std::vector<float> forward(const Layout& lay, const float* video, const float* text) { return forward(lay, video, text, [](int, const std::vector<float>&, const std::vector<float>&) {}); }
};
}  // namespace mref::refiner
