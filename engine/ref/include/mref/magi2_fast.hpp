// MAGI-2 fast CPU forward: same semantics as magi2.hpp (validated reference), restructured for speed:
//  - dense INT8 ConvRot linears pre-dequantised (rotated basis) and pre-packed into fp32 GEMM panels at load (~20 GB RAM)
//  - experts: tokens grouped per (head, expert), INT8 banks unpacked per expert on the fly, single-threaded GEMM per task
//  - attention: per (head, 64-query block) GEMMs over all keys, sink folded into the softmax denominator
//  - fp32 accumulation (reference uses double); experiment hooks (g_act_bits, g_prot_*, g_route, g_margin) honoured
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <omp.h>
#include "magi2.hpp"
#include "sgemm_avx2.hpp"
#include "vexp.hpp"
#include "st_write.hpp"

namespace mref::magi2 {

struct FastLin { PackedB P; int group = 0; long N = 0, K = 0; };
// phase timers (seconds), printed by tools: 0 mhc+connect, 1 attn linears, 2 attn core, 3 dense mlp, 4 moe dense linears, 5 moe routing, 6 moe experts, 7 norms/rope/misc
inline double g_tm[8] = {0};
inline std::string g_attn_dump_prefix; inline std::vector<int> g_attn_dump_layers;
// per-stage dump of one layer (validation of the GPU kernels): set g_ld + g_ld_layer, every stage adds its tensors
inline StOut* g_ld = nullptr; inline int g_ld_layer = -1;
inline void ld(int layer, const char* name, std::vector<long> shape, const std::vector<float>& v) { if (g_ld && layer == g_ld_layer) g_ld->add(name, shape, v); }
struct Tm { int i; std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now(); explicit Tm(int k) : i(k) {} ~Tm() { g_tm[i] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } };
inline FastLin make_fast(const QLin& L) { FastLin F; F.P = pack_b_i8(L.q, L.s, L.N, L.K); F.group = L.group; F.N = L.N; F.K = L.K; return F; }
inline FastLin make_fast_f(const std::vector<float>& W, long N, long K) { FastLin F; F.P = pack_b(W.data(), N, K); F.N = N; F.K = K; return F; }

inline void fake_quant_rows_par(float* x, long rows, long K, long tok0) {
  if (g_act_bits != 8 && g_act_bits != 16) return;
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; ++r) fake_quant_rows(x + r * K, 1, K, tok0 + r);
}
// y[M,N] = linear(x); quantised linears rotate + (optionally) fake-quantise their input like the reference
inline void fast_fwd(const FastLin& F, const float* x, long M, float* y, long tok0 = 0) {
  if (!F.group) { sgemm_packed(x, F.K, M, F.P, y, F.N); return; }
  std::vector<float> xr(x, x + M * F.K); hadamard_rows(xr.data(), M, F.K, F.group); fake_quant_rows_par(xr.data(), M, F.K, tok0);
  sgemm_packed(xr.data(), F.K, M, F.P, y, F.N); }
inline void fast_mod(const std::vector<FastLin>& Ls, const float* x, long M, const Groups& g, float* y) {
  if (Ls.size() == 1) { fast_fwd(Ls[0], x, M, y); return; }
  long off = 0; for (int m = 0; m < 3; ++m) { if (g.n[m]) fast_fwd(Ls[m], x + off * Ls[m].K, g.n[m], y + off * Ls[m].N, off); off += g.n[m]; } }

struct FastLayer {
  const LayerW* w = nullptr;  // small parameters (norms, mhc, sinks, routers, int8 bank pointers)
  std::vector<FastLin> qkv, proj, lin_g, up_gate, down, ms_fc1, ms_fc2; FastLin split, merge, sh_fc1, sh_fc2, phi[2]; std::vector<PackedB> router;  // router per moe head
};
inline FastLayer make_fast_layer(const LayerW& l) {
  FastLayer f; f.w = &l;
  for (auto& q : l.qkv) f.qkv.push_back(make_fast(q)); for (auto& q : l.proj) f.proj.push_back(make_fast(q));
  for (auto& g : l.lin_g) f.lin_g.push_back(make_fast_f(g, HEADS, HID));
  for (int b = 0; b < 2; ++b) { std::vector<float> t((size_t)24 * WIDTH); for (long k = 0; k < WIDTH; ++k) for (int c = 0; c < 24; ++c) t[c * WIDTH + k] = l.phi[b][k * 24 + c]; f.phi[b] = make_fast_f(t, 24, WIDTH); }
  if (l.mm) { for (auto& q : l.up_gate) f.up_gate.push_back(make_fast(q)); for (auto& q : l.down) f.down.push_back(make_fast(q)); }
  else { f.split = make_fast(l.split); f.merge = make_fast(l.merge); f.sh_fc1 = make_fast(l.sh_fc1); f.sh_fc2 = make_fast(l.sh_fc2);
    for (auto& q : l.ms_fc1) f.ms_fc1.push_back(make_fast(q)); for (auto& q : l.ms_fc2) f.ms_fc2.push_back(make_fast(q));
    for (int h = 0; h < MOE_HEADS; ++h) f.router.push_back(pack_b(l.router_w.data() + (long)h * EXPERTS * MOE_HDIM, EXPERTS, MOE_HDIM)); }
  return f; }

inline void fast_attention(const FastLayer& f, const float* xin, long N, const Groups& g, const Rope& R, float* out) {
  const LayerW& l = *f.w; std::vector<float> xn(N * HID); rmsnorm_mod(xin, N, HID, l.attn_pre, &g, xn.data());
  std::vector<float> gates(N * HEADS), qkv(N * 3 * HID); { Tm t(1); fast_mod(f.lin_g, xn.data(), N, g, gates.data()); fast_mod(f.qkv, xn.data(), N, g, qkv.data()); }
  Tm tcore(2);
  std::vector<float> Q(N * HID), Kt(N * HID);
  const long nmod = (long)l.q_norm.size() / HDIM; auto mod_of = [&](long n) { if (nmod == 1) return 0L; return n < g.n[0] ? 0L : (n < g.n[0] + g.n[1] ? 1L : 2L); };
#pragma omp parallel for collapse(2) schedule(static)
  for (long n = 0; n < N; ++n) for (int h = 0; h < HEADS; ++h) for (int which = 0; which < 2; ++which) {
    const float* src = qkv.data() + n * 3 * HID + which * HID + h * HDIM; const float* w = (which ? l.k_norm : l.q_norm).data() + mod_of(n) * HDIM;
    double ss = 0; for (int d = 0; d < HDIM; ++d) ss += (double)src[d] * src[d]; float r = 1.0f / std::sqrt((float)(ss / HDIM) + EPS);
    float t[HDIM]; for (int d = 0; d < HDIM; ++d) t[d] = src[d] * r * (w[d] + 1.0f);
    float* dst = (which ? Kt : Q).data() + n * HID + h * HDIM;
    for (int fi = 0; fi < ROT / 2; ++fi) { float c = R.cs[n * 48 + fi], s = R.sn[n * 48 + fi], a = t[fi], b = t[fi + ROT / 2]; dst[fi] = a * c - b * s; dst[fi + ROT / 2] = b * c + a * s; }
    for (int d = ROT; d < HDIM; ++d) dst[d] = t[d]; }
  if (!g_attn_dump_prefix.empty() && std::find(g_attn_dump_layers.begin(), g_attn_dump_layers.end(), l.idx) != g_attn_dump_layers.end()) {
    // raw dump for GPU kernel replay: int32 header {magic, N, HEADS, HDIM, n_video, n_audio, n_text, layer}, then fp32 Q, K, V [N][24][128], gates [N][24], sinks [24]
    char fn[512]; snprintf(fn, sizeof fn, "%s_L%02d.bin", g_attn_dump_prefix.c_str(), l.idx); FILE* fp = fopen(fn, "wb");
    if (fp) { int hd[8] = {0x4D324154, (int)N, HEADS, HDIM, (int)g.n[0], (int)g.n[1], (int)g.n[2], l.idx}; fwrite(hd, 4, 8, fp); fwrite(Q.data(), 4, N * HID, fp); fwrite(Kt.data(), 4, N * HID, fp);
      for (long n = 0; n < N; ++n) fwrite(qkv.data() + n * 3 * HID + 2 * HID, 4, HID, fp); fwrite(gates.data(), 4, N * HEADS, fp); fwrite(l.sinks.data(), 4, HEADS, fp); fclose(fp); } }
  ld(l.idx, "xn_attn", {N, HID}, xn); ld(l.idx, "gates", {N, HEADS}, gates); ld(l.idx, "qkv", {N, 3 * HID}, qkv); ld(l.idx, "Qn", {N, HID}, Q); ld(l.idx, "Kn", {N, HID}, Kt);
  // pack K_h ([N][128] -> panels over N) and V_h^T ([128][N]) per head
  std::vector<PackedB> Kp(HEADS), Vp(HEADS);
#pragma omp parallel for schedule(static)
  for (int h = 0; h < HEADS; ++h) {
    PackedB& K = Kp[h]; K.N = N; K.K = HDIM; K.p.assign(K.panels() * HDIM * 16, 0.0f);
    for (long n = 0; n < N; ++n) { const float* src = Kt.data() + n * HID + h * HDIM; float* dst = K.p.data() + (n / 16) * HDIM * 16 + (n % 16); for (int d = 0; d < HDIM; ++d) dst[d * 16] = src[d]; }
    PackedB& V = Vp[h]; V.N = HDIM; V.K = N; V.p.assign(V.panels() * N * 16, 0.0f);
    for (long n = 0; n < N; ++n) { const float* src = qkv.data() + n * 3 * HID + 2 * HID + h * HDIM; for (int d = 0; d < HDIM; ++d) V.p[(d / 16) * N * 16 + n * 16 + (d % 16)] = src[d]; } }
  std::vector<float> att(N * HID); const float scale = 1.0f / std::sqrt((float)HDIM); constexpr long QB = 64; const long nqb = (N + QB - 1) / QB;
#pragma omp parallel
  { std::vector<float> S, O(QB * HDIM), abuf;
#pragma omp for collapse(2) schedule(dynamic, 1)
    for (int h = 0; h < HEADS; ++h) for (long qb = 0; qb < nqb; ++qb) {
      const long q0 = qb * QB, mq = std::min(QB, N - q0); S.resize(mq * N);
      sgemm_packed_st(Q.data() + q0 * HID + h * HDIM, HID, mq, Kp[h], S.data(), N, false, abuf);
      const float sink = l.sinks[h]; std::vector<float> den(mq);
      for (long i = 0; i < mq; ++i) { float* s = S.data() + i * N; const float mx = max_scaled(s, N, scale, sink);  // scale > 0
        double d = std::exp((double)sink - mx) + exp_scale_sum(s, N, scale, mx); den[i] = (float)d; }
      sgemm_packed_st(S.data(), N, mq, Vp[h], O.data(), HDIM, false, abuf);
      for (long i = 0; i < mq; ++i) { const float gt = sigm(gates[(q0 + i) * HEADS + h]); float* dst = att.data() + (q0 + i) * HID + h * HDIM; for (int e = 0; e < HDIM; ++e) dst[e] = O[i * HDIM + e] / den[i] * gt; } } }
  ld(l.idx, "att", {N, HID}, att);
  { Tm t(1); fast_mod(f.proj, att.data(), N, g, out); } }

inline void fast_dense_mlp(const FastLayer& f, const float* xin, long N, const Groups& g, float* out) { Tm tt(3);
  const LayerW& l = *f.w; std::vector<float> xn(N * HID); rmsnorm_mod(xin, N, HID, l.mlp_pre, &g, xn.data());
  const long I2 = f.up_gate[0].N, I = I2 / 2; std::vector<float> ug(N * I2), act(N * I); fast_mod(f.up_gate, xn.data(), N, g, ug.data());
#pragma omp parallel for schedule(static)
  for (long n = 0; n < N; ++n) for (long i = 0; i < I; ++i) act[n * I + i] = swiglu7(ug[n * I2 + 2 * i], ug[n * I2 + 2 * i + 1]);
  ld(l.idx, "xn_mlp", {N, HID}, xn); ld(l.idx, "ug", {N, I2}, ug); ld(l.idx, "act", {N, I}, act);
  fast_mod(f.down, act.data(), N, g, out); }

inline void fast_moe(const FastLayer& f, const float* xin, long N, const Groups& g, float* out) {
  const LayerW& l = *f.w; std::vector<float> xn(N * HID); rmsnorm_mod(xin, N, HID, l.mlp_pre, &g, xn.data());
  std::vector<float> moe_in(N * HID); { Tm t(4); fast_fwd(f.split, xn.data(), N, moe_in.data()); }
  auto tr0 = std::chrono::steady_clock::now();
  std::vector<float> rot_in(moe_in); hadamard_rows(rot_in.data(), N * MOE_HEADS, MOE_HDIM, l.gate_bank.group);
  if (g_act_bits) {
#pragma omp parallel for schedule(static)
    for (long r = 0; r < N * MOE_HEADS; ++r) fake_quant_rows(rot_in.data() + r * MOE_HDIM, 1, MOE_HDIM, r / MOE_HEADS); }
  // routing (sigmoid scores on the un-rotated slice, top-6 on score + bias, L1-normalised scores x 4.9)
  std::vector<int> sel(N * MOE_HEADS * TOPK); std::vector<float> prob(N * MOE_HEADS * TOPK);
  for (int h = 0; h < MOE_HEADS; ++h) { std::vector<float> sc(N * EXPERTS); sgemm_packed(moe_in.data() + h * MOE_HDIM, HID, N, f.router[h], sc.data(), EXPERTS);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) { float score[EXPERTS], key[EXPERTS]; for (int e = 0; e < EXPERTS; ++e) { score[e] = sigm(sc[n * EXPERTS + e]); key[e] = score[e] + l.router_b[h * EXPERTS + e]; }
      int s[TOPK]; bool used[EXPERTS] = {false};
      for (int t = 0; t < TOPK; ++t) { int b = -1; for (int e = 0; e < EXPERTS; ++e) if (!used[e] && (b < 0 || key[e] > key[b])) b = e; s[t] = b; used[b] = true; }
      double ssum = 0; for (int t = 0; t < TOPK; ++t) ssum += score[s[t]];
      for (int t = 0; t < TOPK; ++t) { sel[(n * MOE_HEADS + h) * TOPK + t] = s[t]; prob[(n * MOE_HEADS + h) * TOPK + t] = (float)(score[s[t]] / std::max(ssum, 1e-12)) * ROUTE_SCALE;
        if (g_route) (*g_route)[((l.idx * N + n) * MOE_HEADS + h) * TOPK + t] = s[t]; }
      if (g_margin) { float k7 = -1e30f; for (int e = 0; e < EXPERTS; ++e) if (!used[e]) k7 = std::max(k7, key[e]); (*g_margin)[(l.idx * N + n) * MOE_HEADS + h] = key[s[TOPK - 1]] - k7; } } }
  // dispatch lists per global expert
  const long GE = (long)MOE_HEADS * EXPERTS; std::vector<std::vector<long>> lists(GE);  // entries: (n*12+h)*6+t
  for (long n = 0; n < N; ++n) for (int h = 0; h < MOE_HEADS; ++h) for (int t = 0; t < TOPK; ++t) { long id = (n * MOE_HEADS + h) * TOPK + t; lists[h * EXPERTS + sel[id]].push_back(id); }
  g_tm[5] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count(); auto te0 = std::chrono::steady_clock::now();
  std::vector<float> Y(N * MOE_HEADS * TOPK * MOE_HDIM);
#pragma omp parallel
  { PackedB P; std::vector<float> X, G, U, H, D, abuf;
#pragma omp for schedule(dynamic, 1)
    for (long ge = 0; ge < GE; ++ge) { const auto& L = lists[ge]; const long m = (long)L.size(); if (!m) continue;
      X.resize(m * MOE_HDIM); G.resize(m * DEXP); U.resize(m * DEXP); H.resize(m * DEXP); D.resize(m * MOE_HDIM);
      for (long i = 0; i < m; ++i) { const long row = L[i] / TOPK; memcpy(X.data() + i * MOE_HDIM, rot_in.data() + row * MOE_HDIM, MOE_HDIM * sizeof(float)); }
      pack_b_i8_into(l.gate_bank.q + ge * DEXP * MOE_HDIM, l.gate_bank.s + ge * DEXP, DEXP, MOE_HDIM, P); sgemm_packed_st(X.data(), MOE_HDIM, m, P, G.data(), DEXP, false, abuf);
      pack_b_i8_into(l.up_bank.q + ge * DEXP * MOE_HDIM, l.up_bank.s + ge * DEXP, DEXP, MOE_HDIM, P); sgemm_packed_st(X.data(), MOE_HDIM, m, P, U.data(), DEXP, false, abuf);
      for (long i = 0; i < m * DEXP; ++i) H[i] = swiglu7(G[i], U[i]);
      for (long i = 0; i < m; ++i) { float* hr = H.data() + i * DEXP; for (long k = 0; k < DEXP; k += l.down_bank.group) hadamard_group(hr + k, l.down_bank.group); fake_quant_rows(hr, 1, DEXP, L[i] / TOPK / MOE_HEADS); }
      pack_b_i8_into(l.down_bank.q + ge * MOE_HDIM * DEXP, l.down_bank.s + ge * MOE_HDIM, MOE_HDIM, DEXP, P); sgemm_packed_st(H.data(), DEXP, m, P, D.data(), MOE_HDIM, false, abuf);
      for (long i = 0; i < m; ++i) { const float p = prob[L[i]]; float* y = Y.data() + L[i] * MOE_HDIM; for (int o = 0; o < MOE_HDIM; ++o) y[o] = D[i * MOE_HDIM + o] * p; } } }
  g_tm[6] += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
  std::vector<float> moe_out(N * HID); Tm tl(4);
#pragma omp parallel for collapse(2) schedule(static)
  for (long n = 0; n < N; ++n) for (int h = 0; h < MOE_HEADS; ++h) for (int o = 0; o < MOE_HDIM; ++o) { double a = 0; for (int t = 0; t < TOPK; ++t) a += Y[((n * MOE_HEADS + h) * TOPK + t) * MOE_HDIM + o]; moe_out[n * HID + h * MOE_HDIM + o] = (float)a; }
  std::vector<float> routed(N * HID); fast_fwd(f.merge, moe_out.data(), N, routed.data());
  if (g_ld && l.idx == g_ld_layer) { std::vector<float> sf(sel.begin(), sel.end()); ld(l.idx, "sel", {N, MOE_HEADS, TOPK}, sf); ld(l.idx, "prob", {N, MOE_HEADS, TOPK}, prob); ld(l.idx, "xn_mlp", {N, HID}, xn); ld(l.idx, "moe_in", {N, HID}, moe_in); ld(l.idx, "moe_out", {N, HID}, moe_out); ld(l.idx, "routed", {N, HID}, routed); }
  const long S2 = f.sh_fc1.N, S = S2 / 2; std::vector<float> h1(N * S2), a1(N * S), sh(N * HID), sp(N * HID);
  fast_fwd(f.sh_fc1, xn.data(), N, h1.data());
#pragma omp parallel for schedule(static)
  for (long n = 0; n < N; ++n) for (long i = 0; i < S; ++i) a1[n * S + i] = swiglu7(h1[n * S2 + 2 * i], h1[n * S2 + 2 * i + 1]);
  fast_fwd(f.sh_fc2, a1.data(), N, sh.data());
  fast_mod(f.ms_fc1, xn.data(), N, g, h1.data());
#pragma omp parallel for schedule(static)
  for (long n = 0; n < N; ++n) for (long i = 0; i < S; ++i) a1[n * S + i] = swiglu7(h1[n * S2 + 2 * i], h1[n * S2 + 2 * i + 1]);
  fast_mod(f.ms_fc2, a1.data(), N, g, sp.data()); ld(l.idx, "shared", {N, HID}, sh); ld(l.idx, "specific", {N, HID}, sp);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < N * HID; ++i) out[i] = routed[i] + (sh[i] + sp[i]); }

inline void fast_layer_forward(const FastLayer& f, std::vector<float>& x, long N, const Groups& g, const Rope& R) {
  const LayerW& l = *f.w; const float ms = 1.0f / std::sqrt((float)WIDTH); std::vector<float> lg(N * 24), bin(N * HID), bout(N * HID), xn(N * WIDTH);
  ld(l.idx, "x_in", {N, WIDTH}, x);
  for (int b = 0; b < 2; ++b) {
    { Tm t(0); rmsnorm_mod(x.data(), N, WIDTH, l.mhc_norm, &g, xn.data()); sgemm_packed(xn.data(), WIDTH, N, f.phi[b].P, lg.data(), 24); }
    ld(l.idx, b ? "lg_mlp" : "lg_attn", {N, 24}, lg);
    { Tm t(0);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) { float w[STREAMS]; for (int s = 0; s < STREAMS; ++s) w[s] = sigm(l.a_pre[b] * ms * lg[n * 24 + s] + l.b_pre[b][s]);
      for (int c = 0; c < HID; ++c) { float a = 0; for (int s = 0; s < STREAMS; ++s) a += w[s] * x[n * WIDTH + s * HID + c]; bin[n * HID + c] = a; } }
    }
    ld(l.idx, b ? "bin_mlp" : "bin_attn", {N, HID}, bin);
    if (b == 0) fast_attention(f, bin.data(), N, g, R, bout.data()); else if (l.mm) fast_dense_mlp(f, bin.data(), N, g, bout.data()); else fast_moe(f, bin.data(), N, g, bout.data());
    ld(l.idx, b ? "bout_mlp" : "bout_attn", {N, HID}, bout);
    Tm tc(0);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) {
      float post[STREAMS], M[STREAMS][STREAMS], mx = -1e30f;
      for (int s = 0; s < STREAMS; ++s) post[s] = 2.0f * sigm(l.a_post[b] * ms * lg[n * 24 + 4 + s] + l.b_post[b][s]);
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { M[i][j] = l.a_res[b] * ms * lg[n * 24 + 8 + i * 4 + j] + l.b_res[b][i * 4 + j]; mx = std::max(mx, M[i][j]); }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = std::exp(M[i][j] - mx);
      for (int it = 0; it < SINKHORN_IT; ++it) {
        for (int j = 0; j < 4; ++j) { float cs = 0; for (int i = 0; i < 4; ++i) cs += M[i][j]; for (int i = 0; i < 4; ++i) M[i][j] /= (cs + 1e-12f); }
        for (int i = 0; i < 4; ++i) { float rs = 0; for (int j = 0; j < 4; ++j) rs += M[i][j]; for (int j = 0; j < 4; ++j) M[i][j] /= (rs + 1e-12f); } }
      float* row = x.data() + n * WIDTH; float nw[WIDTH];
      for (int i = 0; i < 4; ++i) for (int c = 0; c < HID; ++c) { float a = 0; for (int j = 0; j < 4; ++j) a += M[i][j] * row[j * HID + c]; nw[i * HID + c] = a + post[i] * bout[n * HID + c]; }
      memcpy(row, nw, WIDTH * sizeof(float)); }
    ld(l.idx, b ? "x_after_mlp" : "x_after_attn", {N, WIDTH}, x); } }

// Whole model held in RAM: small params + packed dense weights; expert banks stay mmapped INT8.
struct FastModel {
  Checkpoint& ck; Weights W; Adapters A; std::vector<LayerW> lw; std::vector<FastLayer> fl; PackedB pv, pa, pt, plv, pla;
  explicit FastModel(Checkpoint& c) : ck(c), W(c) { A = load_adapters(W); lw.reserve(40); for (int L = 0; L < 40; ++L) lw.push_back(load_layer(W, L)); for (int L = 0; L < 40; ++L) fl.push_back(make_fast_layer(lw[L]));
    pv = pack_b(A.vw.data(), WIDTH, 48); pa = pack_b(A.aw.data(), WIDTH, 64); pt = pack_b(A.tw.data(), WIDTH, 5120); plv = pack_b(A.lv.data(), 48, WIDTH); pla = pack_b(A.la.data(), 64, WIDTH); }
  std::vector<float> pre(const Layout& lay, const float* video, const float* audio, const float* text, float timestep, const Refs* refs = nullptr) {
    const long Nc = lay.clip(), Nr = lay.ref_rows(), Nv = Nc + Nr, nref = (long)lay.refs.size(), N = lay.tokens(); std::vector<float> h(N * WIDTH), vin(Nc * 48), ain(lay.La * 64);
    if (nref && (!refs || (long)refs->rows.size() != Nr * 48 || (long)refs->tokens.size() != nref * 5120)) throw std::runtime_error("layout has references but no matching data");
    for (long tok = 0; tok < Nc; ++tok) for (int c = 0; c < 48; ++c) vin[tok * 48 + c] = video[c * Nc + tok];
    for (long i = 0; i < lay.La; ++i) for (int c = 0; c < 64; ++c) ain[i * 64 + c] = audio[c * lay.La + i];
    sgemm_packed(vin.data(), 48, Nc, pv, h.data(), WIDTH); if (Nr) sgemm_packed(refs->rows.data(), 48, Nr, pv, h.data() + Nc * WIDTH, WIDTH);
    sgemm_packed(ain.data(), 64, lay.La, pa, h.data() + Nv * WIDTH, WIDTH); sgemm_packed(text, 5120, lay.Lt, pt, h.data() + (Nv + lay.La) * WIDTH, WIDTH);
    if (nref) sgemm_packed(refs->tokens.data(), 5120, nref, pt, h.data() + (Nv + lay.La + lay.Lt) * WIDTH, WIDTH);
    const float t = (float)(std::trunc((double)timestep) / 1000.0), pos = t * 1000.0f;
#pragma omp parallel for schedule(static)
    for (long n = 0; n < N; ++n) { const float* b = n < Nv ? A.vb.data() : (n < Nv + lay.La ? A.ab.data() : A.tb.data()); float* r = h.data() + n * WIDTH; for (long c = 0; c < WIDTH; ++c) r[c] += b[c];
      const float p = (n < Nc || (n >= Nv && n < Nv + lay.La)) ? pos : 0.0f;
      for (int i = 0; i < TIME_CH / 2; ++i) { float fq = std::exp(-std::log(10000.0f) * (float)i / (TIME_CH / 2)), arg = p * fq; r[i] = std::cos(arg); r[TIME_CH / 2 + i] = std::sin(arg); } }
    return h; }
  void post(const Layout& lay, const std::vector<float>& h, std::vector<float>& vout, std::vector<float>& aout) {
    const long Nv = lay.clip(), a0 = lay.groups().n[0]; std::vector<float> xn(std::max(Nv, lay.La) * WIDTH), y(std::max(Nv, lay.La) * 64);
    rmsnorm_mod(h.data(), Nv, WIDTH, A.nv, nullptr, xn.data()); sgemm_packed(xn.data(), WIDTH, Nv, plv, y.data(), 48);
    vout.assign(48 * Nv, 0); for (long tok = 0; tok < Nv; ++tok) for (int c = 0; c < 48; ++c) vout[c * Nv + tok] = y[tok * 48 + c];
    rmsnorm_mod(h.data() + a0 * WIDTH, lay.La, WIDTH, A.na, nullptr, xn.data()); sgemm_packed(xn.data(), WIDTH, lay.La, pla, y.data(), 64);
    aout.assign(64 * lay.La, 0); for (long i = 0; i < lay.La; ++i) for (int c = 0; c < 64; ++c) aout[c * lay.La + i] = y[i * 64 + c]; }
  // video [48][T][H][W], audio [64][La], text [Lt][5120] -> velocity video [48][Nv], audio [64][La]
  void forward(const Layout& lay, const float* video, const float* audio, const float* text, float timestep, std::vector<float>& vout, std::vector<float>& aout,
               std::vector<std::vector<float>>* layer_out = nullptr, const Refs* refs = nullptr) {
    const long N = lay.tokens(); Groups g = lay.groups(); Rope R = make_rope(lay, A.bands);
    auto x = pre(lay, video, audio, text, timestep, refs);
    for (int L = 0; L < 40; ++L) { fast_layer_forward(fl[L], x, N, g, R); if (layer_out) layer_out->push_back(x); }
    post(lay, x, vout, aout); }
};
}  // namespace mref::magi2
