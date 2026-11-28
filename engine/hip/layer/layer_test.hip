// MAGI-2 layer kernels on gfx1201: stage-by-stage validation against a CPU dump of one REAL layer (ref/tools/magi2_layer_dump),
// then the whole layer chained on the GPU, then (optional) the adapters and the glue kernels timed at 540p size.
// Teacher forcing: every stage gets the CPU reference's input (rounded to bf16, the engine's activation format) and is compared
// with the CPU reference's fp32 output, so each number isolates one kernel. Errors are reported per token modality.
// usage: layer_test <ckpt_dir> <LNN.safetensors> [final.safetensors cond.safetensors]     env LAYER_BENCH_T=57651 -> glue timing
#include "layer_k.hpp"
#include "../gemm/route_k.hpp"
#include "../attn/attn_bf16_k.hpp"
#include "../attn/attn_q8_k.hpp"
#include "mref/magi2.hpp"
#include <array>
#include <chrono>
#include <set>
#include <thread>
using namespace mref::magi2;
typedef std::vector<float> VF;
static long GN[3];
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T* dalloc(size_t n) { T* p = nullptr; CHECK(hipMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); return p; }
template <class T> static T* dup(const T* h, size_t n) { T* p = dalloc<T>(n); CHECK(hipMemcpy(p, h, n * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T> static T* dup(const std::vector<T>& v) { return dup(v.data(), v.size()); }
template <class T> static void upl(T* d, const std::vector<T>& v) { CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
template <class T> static std::vector<T> down(const T* p, size_t n) { CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize()); std::vector<T> v(n); CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }
static std::vector<__bf16> to_bf(const VF& v) { std::vector<__bf16> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = (__bf16)v[i]; return o; }
static VF bf_down(const __bf16* p, size_t n) { auto b = down(p, n); VF f(n); for (size_t i = 0; i < n; ++i) f[i] = (float)b[i]; return f; }
template <class F> static void par_for(long n, F f) { const long nt = std::max(1L, std::min<long>(std::thread::hardware_concurrency(), n)); std::vector<std::thread> th; for (long i = 0; i < nt; ++i) th.emplace_back([=, &f] { for (long j = i; j < n; j += nt) f(j); }); for (auto& t : th) t.join(); }
static int mod_of(long t) { return t < GN[0] ? 0 : (t < GN[0] + GN[1] ? 1 : 2); }
static void rep(const char* name, const VF& got, const VF& ref, long W, const char* note = "") {
  double d[3] = {0, 0, 0}, r[3] = {0, 0, 0}, mx = 0; const long T = GN[0] + GN[1] + GN[2];
  for (long t = 0; t < T; ++t) { const int m = mod_of(t); for (long w = 0; w < W; ++w) { const double e = (double)got[t * W + w] - ref[t * W + w]; d[m] += e * e; r[m] += (double)ref[t * W + w] * ref[t * W + w]; mx = std::max(mx, std::fabs(e)); } }
  printf("  %-50s rel err %%: video %8.4f | audio %8.4f | text %8.4f | max |diff| %.3g %s\n", name, 100 * std::sqrt(d[0] / std::max(r[0], 1e-300)), 100 * std::sqrt(d[1] / std::max(r[1], 1e-300)), 100 * std::sqrt(d[2] / std::max(r[2], 1e-300)), mx, note); fflush(stdout); }
struct Lin { int N = 0, K = 0, nmod = 0; int8_t* w[3] = {nullptr, nullptr, nullptr}; float* ws[3] = {nullptr, nullptr, nullptr}; };

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: layer_test <ckpt_dir> <LNN.safetensors> [final.safetensors cond.safetensors]\n"); return 2; }
  mref::Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); Weights W(ck); mref::SafetensorsFile F(argv[2]);
  auto getf = [](mref::SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); VF v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; };
  auto get = [&](const std::string& n) { return getf(F, n); };
  const int L = atoi(F.meta.at("layer").c_str()); GN[0] = atol(F.meta.at("n_video").c_str()); GN[1] = atol(F.meta.at("n_audio").c_str()); GN[2] = atol(F.meta.at("n_text").c_str());
  const long T = GN[0] + GN[1] + GN[2]; const int Spad = (int)((T + 63) / 64 * 64); LayerW l = load_layer(W, L);
  printf("layer %d (%s), %ld tokens (video %ld, audio %ld, text %ld)\n", L, l.mm ? "modality-dense MLP" : "MoE", T, GN[0], GN[1], GN[2]); fflush(stdout);
  const double tw0 = now_ms();
  // ------------------------------------------------------------------ weights in engine layouts
  auto tile_w = [&](const QLin& q) { const long N = q.N, K = q.K, Nt = (N + 255) / 256 * 256; std::vector<int8_t> Wt((size_t)Nt * K, 0);
    par_for(N, [&](long n) { for (long k = 0; k < K; ++k) { const long kin = k % 256, kk = k - kin + 16 * (kin % 16) + kin / 16; Wt[((size_t)(n / 256) * (K / 64) + kk / 64) * (256 * 64) + (size_t)(n % 256) * 64 + kk % 64] = q.q[n * K + k]; } }); return Wt; };
  auto make_lin = [&](const std::vector<QLin>& qs) { Lin o; o.N = (int)qs[0].N; o.K = (int)qs[0].K; o.nmod = (int)qs.size(); for (size_t m = 0; m < qs.size(); ++m) { o.w[m] = dup(tile_w(qs[m])); o.ws[m] = dup(qs[m].s, (size_t)o.N); } return o; };
  // small-N bf16 GEMM weights: [K/64][P][64][64], fp32 weight = sum of P bf16 parts
  auto tile_small = [&](const VF& Wn, int N, int K, int P) { std::vector<__bf16> o((size_t)(K / 64) * P * 64 * 64, (__bf16)0.0f);
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) { const float w = Wn[(size_t)n * K + k]; const __bf16 hi = (__bf16)w, mid = (__bf16)(w - (float)hi), lo = (__bf16)(w - (float)hi - (float)mid); const __bf16 part[3] = {hi, mid, lo};
      for (int p = 0; p < P; ++p) o[(((size_t)(k / 64) * P + p) * 64 + n) * 64 + k % 64] = part[p]; } return o; };
  auto plus1 = [](VF v) { for (auto& x : v) x += 1.0f; return v; };
  const int nm_mhc = (int)(l.mhc_norm.size() / WIDTH), nm_ap = (int)(l.attn_pre.size() / HID), nm_mp = (int)(l.mlp_pre.size() / HID), nm_qk = (int)(l.q_norm.size() / HDIM), nm_g = (int)l.lin_g.size();
  VF phiF[2][3]; __bf16* d_phi[2][3] = {}; float* d_par[2];
  for (int b = 0; b < 2; ++b) { for (int m = 0; m < nm_mhc; ++m) { phiF[b][m].resize((size_t)24 * WIDTH);   // RMSNorm gain folded into phi: logits = r_row * (x . phi')
      for (int c = 0; c < 24; ++c) for (int k = 0; k < WIDTH; ++k) phiF[b][m][(size_t)c * WIDTH + k] = (l.mhc_norm[(size_t)m * WIDTH + k] + 1.0f) * l.phi[b][(size_t)k * 24 + c]; d_phi[b][m] = dup(tile_small(phiF[b][m], 24, WIDTH, 3)); }
    VF par(27); par[0] = l.a_pre[b]; par[1] = l.a_post[b]; par[2] = l.a_res[b]; for (int s = 0; s < 4; ++s) { par[3 + s] = l.b_pre[b][s]; par[7 + s] = l.b_post[b][s]; } for (int i = 0; i < 16; ++i) par[11 + i] = l.b_res[b][i]; d_par[b] = dup(par); }
  float *d_gattn = dup(plus1(l.attn_pre)), *d_gmlp = dup(plus1(l.mlp_pre)), *d_qn = dup(plus1(l.q_norm)), *d_kn = dup(plus1(l.k_norm)), *d_sink = dup(l.sinks);
  __bf16* d_wg[3] = {}; for (int m = 0; m < nm_g; ++m) d_wg[m] = dup(tile_small(l.lin_g[m], 24, HID, 1));
  Lin qkv = make_lin(l.qkv), proj = make_lin(l.proj), upg, dwn, split, merge, sh1, sh2, ms1, ms2;
  const int B6 = moe8f::BMR, nt_max = (int)((T * TOPK + B6 - 1) / B6) + EXPERTS; const long Rp = (long)nt_max * B6;
  const size_t GUS = (size_t)moe8::GU_BLOCKS * moe8::GU_KB * 256 * 64, DNS = (size_t)moe8::DN_KB * 256 * 64, RS = (size_t)3 * 4 * 256 * 64, NE = (size_t)MOE_HEADS * EXPERTS;
  int8_t *d_wgu = nullptr, *d_wd = nullptr; float *d_sg = nullptr, *d_su = nullptr, *d_sd = nullptr, *d_rb = nullptr; __bf16* d_wr = nullptr;
  if (l.mm) { upg = make_lin(l.up_gate); dwn = make_lin(l.down); }
  else { split = make_lin({l.split}); merge = make_lin({l.merge}); sh1 = make_lin({l.sh_fc1}); sh2 = make_lin({l.sh_fc2}); ms1 = make_lin(l.ms_fc1); ms2 = make_lin(l.ms_fc2);
    std::vector<int8_t> Wgu(NE * GUS), Wd(NE * DNS); const int8_t *G = l.gate_bank.q, *U = l.up_bank.q, *Dw = l.down_bank.q;
    par_for((long)NE, [&](long e) { for (int n = 0; n < DEXP; ++n) for (int k = 0; k < 256; ++k) { const int kk = 16 * (k % 16) + k / 16, rg = (n / 16) * 32 + n % 16, ru = rg + 16;
        Wgu[(((size_t)e * moe8::GU_BLOCKS + rg / 256) * moe8::GU_KB + kk / 64) * (256 * 64) + (size_t)(rg % 256) * 64 + kk % 64] = G[((size_t)e * DEXP + n) * 256 + k];
        Wgu[(((size_t)e * moe8::GU_BLOCKS + ru / 256) * moe8::GU_KB + kk / 64) * (256 * 64) + (size_t)(ru % 256) * 64 + kk % 64] = U[((size_t)e * DEXP + n) * 256 + k]; }
      for (int n = 0; n < 256; ++n) for (int k = 0; k < DEXP; ++k) { const int kin = k % 256, kk = (k / 256) * 256 + 16 * (kin % 16) + kin / 16; Wd[((size_t)e * moe8::DN_KB + kk / 64) * (256 * 64) + (size_t)n * 64 + kk % 64] = Dw[((size_t)e * 256 + n) * DEXP + k]; } });
    d_wgu = dup(Wgu); d_wd = dup(Wd); d_sg = dup(l.gate_bank.s, NE * DEXP); d_su = dup(l.up_bank.s, NE * DEXP); d_sd = dup(l.down_bank.s, NE * 256); d_rb = dup(l.router_b);
    std::vector<__bf16> Wrt((size_t)MOE_HEADS * RS); for (int h = 0; h < MOE_HEADS; ++h) for (int n = 0; n < 256; ++n) for (int k = 0; k < 256; ++k) { const float w = l.router_w[((size_t)h * 256 + n) * 256 + k]; const __bf16 hi = (__bf16)w, mid = (__bf16)(w - (float)hi), lo = (__bf16)(w - (float)hi - (float)mid); const __bf16 part[3] = {hi, mid, lo};
      for (int q = 0; q < 3; ++q) Wrt[(size_t)h * RS + (((size_t)q * 4 + k / 64) * 256 + n) * 64 + k % 64] = part[q]; }
    d_wr = dup(Wrt); }
  printf("weights converted to engine layouts and uploaded in %.1f s\n", (now_ms() - tw0) / 1000); fflush(stdout);
  // ------------------------------------------------------------------ device buffers
  const long Tt = (T + 255) / 256 * 256;
  __bf16 *d_x = dalloc<__bf16>(T * WIDTH), *d_xn = dalloc<__bf16>(T * HID), *d_qkv = dalloc<__bf16>(T * 3 * HID), *d_Q = dalloc<__bf16>(T * HID), *d_K = dalloc<__bf16>(T * HID), *d_att = dalloc<__bf16>(T * HID), *d_bout = dalloc<__bf16>(T * HID), *d_tmp = dalloc<__bf16>(T * HID);
  __bf16 *d_min = dalloc<__bf16>(T * HID), *d_mout = dalloc<__bf16>(T * HID), *d_h1 = dalloc<__bf16>(T * 2560), *d_a1 = dalloc<__bf16>(T * 1280), *d_ug = dalloc<__bf16>(l.mm ? T * 16384 : 1), *d_act = dalloc<__bf16>(l.mm ? T * 8192 : 1), *d_vt = dalloc<__bf16>((size_t)24 * 128 * Spad), *d_y = dalloc<__bf16>((size_t)Rp * 256);
  float *d_r = dalloc<float>(T), *d_lg = dalloc<float>(T * 24), *d_coef = dalloc<float>(T * 24), *d_g = dalloc<float>(T * 24), *d_xs = dalloc<float>(Tt), *d_rc = dalloc<float>(T * 48), *d_rs = dalloc<float>(T * 48), *d_sq = dalloc<float>((size_t)24 * T), *d_ksc = dalloc<float>((size_t)24 * (Spad / 16)), *d_lse = dalloc<float>((size_t)24 * T);
  float *d_score = dalloc<float>(T * 256), *d_prob = dalloc<float>((size_t)MOE_HEADS * T * TOPK), *d_probp = dalloc<float>(Rp), *d_sx = dalloc<float>(T);
  int8_t *d_q = dalloc<int8_t>((size_t)Tt * 8192), *d_q8 = dalloc<int8_t>((size_t)24 * T * 128), *d_k8 = dalloc<int8_t>((size_t)24 * Spad * 128), *d_vt8 = dalloc<int8_t>((size_t)24 * 128 * Spad), *d_xq = dalloc<int8_t>(T * 256);
  unsigned *d_vm = dalloc<unsigned>(24 * 128), *d_cnt = dalloc<unsigned>(EXPERTS), *d_fill = dalloc<unsigned>(EXPERTS);
  int *d_sel = dalloc<int>((size_t)MOE_HEADS * T * TOPK), *d_ebase = dalloc<int>(EXPERTS), *d_tile = dalloc<int>(nt_max), *d_nt = dalloc<int>(1), *d_gather = dalloc<int>(Rp), *d_inv = dalloc<int>(T * TOPK);
  CHECK(hipMemset(d_q, 0, (size_t)Tt * 8192));
  // ------------------------------------------------------------------ stages
  auto ranges = [&](int nmod) { std::vector<std::array<long, 3>> r; if (nmod == 1) r.push_back({0, 0, T}); else { long off = 0; for (int m = 0; m < 3; ++m) { if (GN[m]) r.push_back({(long)m, off, GN[m]}); off += GN[m]; } } return r; };
  auto logits = [&](const __bf16* x, int b, float* lg) { lk::row_rms<<<(unsigned)((T + 7) / 8), 256>>>(x, WIDTH, d_r, (int)T, WIDTH, EPS);
    for (auto [m, off, n] : ranges(nm_mhc)) lk::smalln_gemm<<<(unsigned)((n + lk::SN_BMR - 1) / lk::SN_BMR), lk::SN_NTH>>>(x + off * WIDTH, WIDTH, d_phi[b][m], 3, d_r + off, lg + off * 24, 24, (int)n, 24, WIDTH); };
  auto coeff = [&](const float* lg, int b) { lk::mhc_coeff<<<(unsigned)((T + 255) / 256), 256>>>(lg, d_par[b], d_coef, (int)T); };
  auto bnorm = [&](const __bf16* x, const float* gain, int nmod, __bf16* xn) { lk::branch_in_norm<<<(unsigned)((T + 7) / 8), 256>>>(x, d_coef, gain, xn, (int)T, nmod, (int)GN[0], (int)GN[1], EPS); };
  auto connect = [&](__bf16* x, const __bf16* bout) { lk::mhc_connect<<<(unsigned)((T + 7) / 8), 256>>>(x, bout, d_coef, (int)T); };
  auto gates = [&](const __bf16* xn, float* g) { for (auto [m, off, n] : ranges(nm_g)) lk::smalln_gemm<<<(unsigned)((n + lk::SN_BMR - 1) / lk::SN_BMR), lk::SN_NTH>>>(xn + off * HID, HID, d_wg[m], 1, nullptr, g + off * 24, 24, (int)n, 24, HID); };
  auto linear = [&](const Lin& Ln, const __bf16* x, long ldx, __bf16* c, long ldc, const float* gate, bool acc) {
    for (auto [m, off, n] : ranges(Ln.nmod)) { const float* gp = gate ? gate + off * 24 : nullptr;
      if (Ln.K == 3072) g8::rotq8<12><<<(unsigned)n, 32>>>(x + off * ldx, d_q, d_xs + off, Ln.K, ldx, 256, gp); else g8::rotq8<8><<<(unsigned)n, ((Ln.K / 256 + 7) / 8) * 32>>>(x + off * ldx, d_q, d_xs + off, Ln.K, ldx, 256, gp);
      g8::GemmArgs a{d_q, Ln.w[m], d_xs + off, Ln.ws[m], c + off * ldc, (int)n, Ln.N, Ln.K, ldc};
      if (acc) g8::launch_gemm_v3<4, 4, 4, 4, 0, 0, 1, 1>(a); else g8::launch_gemm_v3<4, 4, 4, 4, 0, 0, 1, 0>(a); } };
  auto qknorm = [&](const __bf16* q3, __bf16* Q, __bf16* K) { lk::qk_norm_rope<<<(unsigned)((T * 48 + 7) / 8), 256>>>(q3, d_qn, d_kn, d_rc, d_rs, Q, K, (int)T, nm_qk, (int)GN[0], (int)GN[1], EPS); };
  const float scale = 1.0f / std::sqrt(128.0f);
  auto attn_i8 = [&](const __bf16* Q, const __bf16* K, const __bf16* V, __bf16* o) {   // V: [T][24][128] with row stride 3*HID (inside qkv)
    CHECK(hipMemsetAsync(d_vm, 0, 24 * 128 * 4, 0)); aq8::vmax_kernel<<<dim3(64, 24, 1), 128>>>(V, d_vm, (int)T, 24, 3 * HID, 0); aq8::quant_vt_i8<<<dim3(Spad / 64, 24, 1), 256>>>(V, d_vm, d_vt8, (int)T, Spad, 24, 3 * HID, 0);
    aq8::quant_rows_i8<<<dim3((unsigned)((T + 7) / 8), 24, 1), 256>>>(Q, d_q8, d_sq, (int)T, 24, HID, 0, 1); aq8::quant_k_g16<<<dim3(Spad / 16, 24, 1), 512>>>(K, d_k8, d_ksc, (int)T, Spad, 24, HID, 0, 1);
    aq8::Args4 a{d_q8, d_k8, d_sq, d_ksc, d_vt8, d_vm, d_sink, o, d_lse, (int)T, Spad, 24, 0, HID, scale}; aq8::attn_fwd_q8v5<<<dim3((unsigned)((T + aq8::BM - 1) / aq8::BM), 24, 1), aq8::NT>>>(a); };
  auto attn_bf = [&](const __bf16* Q, const __bf16* K, const __bf16* V, __bf16* o) { abf::transpose_v<<<dim3(Spad / 64, 24, 1), 256>>>(V, d_vt, (int)T, Spad, 24, 3 * HID, 0);
    abf::AttnArgs2 a{Q, K, d_vt, o, d_lse, d_sink, 0, HID, 128, (long)24 * 128 * Spad, (long)128 * Spad, 0, HID, 128, (int)T, Spad, scale}; abf::attn_fwd_bf16_v2<<<dim3((unsigned)((T + abf::BM2 - 1) / abf::BM2), 24, 1), abf::NT2>>>(a); };
  auto swiglu = [&](const __bf16* in, long ldi, __bf16* out, long ldo, int S) { lk::swiglu_il<<<(unsigned)((T * (S / 8) + 255) / 256), 256>>>(in, ldi, out, ldo, (int)T, S); };
  // routed experts, all 12 heads. selF/probF given ([T][12][6], CPU reference): tables built on the host from those decisions.
  auto moe = [&](const __bf16* min, __bf16* mout, const VF* selF, const VF* probF) {
    for (int h = 0; h < MOE_HEADS; ++h) { int* sel_h = d_sel + (size_t)h * T * TOPK; float* prob_h = d_prob + (size_t)h * T * TOPK;
      if (!selF) { rt::router_scores<<<(unsigned)((T + rt::BMR - 1) / rt::BMR), rt::NTH>>>(min + h * 256, HID, d_wr + (size_t)h * RS, d_score, (int)T);
        CHECK(hipMemsetAsync(d_cnt, 0, EXPERTS * 4, 0)); rt::topk<TOPK><<<(unsigned)((T + 7) / 8), 256>>>(d_score, d_rb + h * EXPERTS, sel_h, prob_h, d_cnt, (int)T, ROUTE_SCALE);
        CHECK(hipMemsetAsync(d_tile, 0xFF, (size_t)nt_max * 4, 0)); CHECK(hipMemsetAsync(d_gather, 0xFF, (size_t)Rp * 4, 0)); CHECK(hipMemsetAsync(d_probp, 0, (size_t)Rp * 4, 0));
        rt::route_prefix<<<1, EXPERTS>>>(d_cnt, d_ebase, d_fill, d_tile, d_nt, B6); rt::route_place<TOPK><<<(unsigned)((T * TOPK + 255) / 256), 256>>>(sel_h, prob_h, d_ebase, d_fill, d_gather, d_probp, d_inv, (int)T); }
      else { std::vector<int> cnt(EXPERTS, 0), eb(EXPERTS), fl(EXPERTS, 0), te(nt_max, -1), ga(Rp, -1), iv((size_t)T * TOPK); std::vector<float> pb(Rp, 0.0f); int nt = 0;
        for (long t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) ++cnt[(int)(*selF)[(t * MOE_HEADS + h) * TOPK + k]];
        for (int e = 0; e < EXPERTS; ++e) { eb[e] = nt * B6; const int k = (cnt[e] + B6 - 1) / B6; for (int i = 0; i < k; ++i) te[nt + i] = e; nt += k; }
        for (long t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) { const int e = (int)(*selF)[(t * MOE_HEADS + h) * TOPK + k]; const int r = eb[e] + fl[e]++; ga[r] = (int)t; pb[r] = (*probF)[(t * MOE_HEADS + h) * TOPK + k]; iv[(size_t)t * TOPK + k] = r; }
        upl(d_tile, te); upl(d_gather, ga); upl(d_probp, pb); upl(d_inv, iv); }
      g8::rotq8<1><<<(unsigned)T, 32>>>(min + h * 256, d_xq, d_sx, 256, HID, 0);
      moe8f::FArgs fa{d_xq, d_gather, d_wgu + (size_t)h * EXPERTS * GUS, d_wd + (size_t)h * EXPERTS * DNS, d_sx, d_sg + (size_t)h * EXPERTS * DEXP, d_su + (size_t)h * EXPERTS * DEXP, d_sd + (size_t)h * EXPERTS * 256, d_probp, d_tile, d_y, 0};
      moe8f::moe_fused<<<nt_max, moe8f::NTH>>>(fa); moe8::moe_scatter<<<(unsigned)((T + 7) / 8), 256>>>(d_y, d_inv, mout + h * 256, (int)T, TOPK, HID); } };
  // ------------------------------------------------------------------ host-side checks
  auto logit_exact = [&](const std::vector<__bf16>& xb, int b, const VF& got) { std::vector<long> rows; for (long t = 0; t < std::min<long>(64, GN[0]); ++t) rows.push_back(t); for (long t = GN[0]; t < T; ++t) rows.push_back(t);
    std::vector<double> dd(rows.size()), rr(rows.size());
    par_for((long)rows.size(), [&](long i) { const long t = rows[i]; const int m = nm_mhc == 1 ? 0 : mod_of(t); const __bf16* xr = &xb[(size_t)t * WIDTH]; double ss = 0; for (int k = 0; k < WIDTH; ++k) ss += (double)(float)xr[k] * (float)xr[k];
      const double r = 1.0 / std::sqrt(ss / WIDTH + EPS); double a = 0, bb = 0;
      for (int c = 0; c < 24; ++c) { double acc = 0; const float* w = &phiF[b][m][(size_t)c * WIDTH]; for (int k = 0; k < WIDTH; ++k) acc += (double)(float)xr[k] * w[k]; acc *= r; const double e = got[t * 24 + c] - acc; a += e * e; bb += acc * acc; } dd[i] = a; rr[i] = bb; });
    double a = 0, bb = 0; for (size_t i = 0; i < rows.size(); ++i) { a += dd[i]; bb += rr[i]; }
    printf("      same kernel vs exact (double) math on the SAME bf16 state, %zu rows: rel err %.2e\n", rows.size(), std::sqrt(a / bb)); };
  auto coef_check = [&](const VF& lg, int b) { VF c = down(d_coef, T * 24); double mx = 0; const float ms = 1.0f / std::sqrt((float)WIDTH);
    for (long n = 0; n < T; ++n) { float M[4][4], mxv = -1e30f;
      for (int s = 0; s < 4; ++s) { mx = std::max(mx, (double)std::fabs(c[n * 24 + s] - sigm(l.a_pre[b] * ms * lg[n * 24 + s] + l.b_pre[b][s]))); mx = std::max(mx, (double)std::fabs(c[n * 24 + 4 + s] - 2.0f * sigm(l.a_post[b] * ms * lg[n * 24 + 4 + s] + l.b_post[b][s]))); }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { M[i][j] = l.a_res[b] * ms * lg[n * 24 + 8 + i * 4 + j] + l.b_res[b][i * 4 + j]; mxv = std::max(mxv, M[i][j]); }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = std::exp(M[i][j] - mxv);
      for (int it = 0; it < SINKHORN_IT; ++it) { for (int j = 0; j < 4; ++j) { float cs = 0; for (int i = 0; i < 4; ++i) cs += M[i][j]; for (int i = 0; i < 4; ++i) M[i][j] /= (cs + 1e-12f); }
        for (int i = 0; i < 4; ++i) { float rs = 0; for (int j = 0; j < 4; ++j) rs += M[i][j]; for (int j = 0; j < 4; ++j) M[i][j] /= (rs + 1e-12f); } }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) mx = std::max(mx, (double)std::fabs(c[n * 24 + 8 + i * 4 + j] - M[i][j])); }
    printf("  %-50s max |diff| vs host fp32 formulas: %.2e\n", b ? "mHC coefficients (mlp): sigmoid, Sinkhorn x20" : "mHC coefficients (attn): sigmoid, Sinkhorn x20", mx); };
  auto route_cmp = [&](const VF& selF, const VF& probF) { auto gs = down(d_sel, (size_t)MOE_HEADS * T * TOPK); auto gp = down(d_prob, (size_t)MOE_HEADS * T * TOPK); long same[3] = {0, 0, 0}, tot[3] = {0, 0, 0}, picks = 0; double pd = 0;
    for (long t = 0; t < T; ++t) for (int h = 0; h < MOE_HEADS; ++h) { const float* cs = &selF[(t * MOE_HEADS + h) * TOPK]; const float* cp = &probF[(t * MOE_HEADS + h) * TOPK]; const int* g = &gs[((size_t)h * T + t) * TOPK]; const float* q = &gp[((size_t)h * T + t) * TOPK]; int hit = 0;
      for (int k = 0; k < TOPK; ++k) for (int j = 0; j < TOPK; ++j) if ((int)cs[k] == g[j]) { ++hit; pd = std::max(pd, (double)std::fabs(cp[k] - q[j])); }
      picks += hit; ++tot[mod_of(t)]; same[mod_of(t)] += hit == TOPK; }
    printf("  %-50s identical top-6 sets, %% of (token, head): video %.3f | audio %.3f | text %.3f; %.4f%% of selections; max |prob diff| on shared picks %.2e\n", "routing vs CPU reference", 100.0 * same[0] / std::max(tot[0], 1L), 100.0 * same[1] / std::max(tot[1], 1L), 100.0 * same[2] / std::max(tot[2], 1L), 100.0 * picks / ((double)T * MOE_HEADS * TOPK), pd); };
  // ------------------------------------------------------------------ teacher-forced stages
  printf("== teacher-forced stages: GPU kernel on the CPU reference's input (bf16), vs the CPU reference's fp32 output ==\n");
  const VF x_in = get("x_in"), lgA = get("lg_attn"), xnA = get("xn_attn"), gatesC = get("gates"), qkvC = get("qkv"), QnC = get("Qn"), KnC = get("Kn"), attC = get("att"), boutA = get("bout_attn"), xA = get("x_after_attn"), lgM = get("lg_mlp"), xnM = get("xn_mlp"), boutM = get("bout_mlp"), xM = get("x_after_mlp");
  VF selC, probC; if (!l.mm) { selC = get("sel"); probC = get("prob"); }
  upl(d_rc, get("rope_cos")); upl(d_rs, get("rope_sin")); const auto xb = to_bf(x_in), xab = to_bf(xA);
  auto gated = [&](VF a) { for (long t = 0; t < T; ++t) for (int h = 0; h < HEADS; ++h) { const float s = sigm(gatesC[t * HEADS + h]); for (int d = 0; d < HDIM; ++d) a[t * HID + h * HDIM + d] *= s; } return a; };
  upl(d_x, xb); logits(d_x, 0, d_lg); { VF g = down(d_lg, T * 24); rep("mHC logits (attn): row rms + fp32-exact GEMM", g, lgA, 24); logit_exact(xb, 0, g); }
  upl(d_lg, lgA); coeff(d_lg, 0); coef_check(lgA, 0); bnorm(d_x, d_gattn, nm_ap, d_xn); rep("branch input + RMSNorm (attn)", bf_down(d_xn, T * HID), xnA, HID);
  upl(d_xn, to_bf(xnA)); gates(d_xn, d_g); rep("attention gate logits (bf16 GEMM)", down(d_g, T * 24), gatesC, 24);
  linear(qkv, d_xn, HID, d_qkv, 3 * HID, nullptr, false); rep("QKV projection (W8A8)", bf_down(d_qkv, T * 3 * HID), qkvC, 3 * HID);
  upl(d_qkv, to_bf(qkvC)); qknorm(d_qkv, d_Q, d_K); rep("per-head q RMSNorm + RoPE", bf_down(d_Q, T * HID), QnC, HID); rep("per-head k RMSNorm + RoPE", bf_down(d_K, T * HID), KnC, HID);
  upl(d_Q, to_bf(QnC)); upl(d_K, to_bf(KnC));
  attn_bf(d_Q, d_K, d_qkv + 2 * HID, d_att); rep("attention, bf16 kernel (gate applied)", gated(bf_down(d_att, T * HID)), attC, HID);
  attn_i8(d_Q, d_K, d_qkv + 2 * HID, d_att); rep("attention, INT8 + Hadamard-128 kernel (gate applied)", gated(bf_down(d_att, T * HID)), attC, HID);
  { VF pre(attC); for (long t = 0; t < T; ++t) for (int h = 0; h < HEADS; ++h) { const float s = sigm(gatesC[t * HEADS + h]); for (int d = 0; d < HDIM; ++d) pre[t * HID + h * HDIM + d] = s > 1e-4f ? pre[t * HID + h * HDIM + d] / s : 0.0f; }
    upl(d_att, to_bf(pre)); upl(d_g, gatesC); linear(proj, d_att, HID, d_bout, HID, d_g, false); rep("gate in the quantiser + output projection (W8A8)", bf_down(d_bout, T * HID), boutA, HID); }
  upl(d_x, xb); upl(d_bout, to_bf(boutA)); connect(d_x, d_bout); rep("mHC connect (attn), in place", bf_down(d_x, T * WIDTH), xA, WIDTH);
  upl(d_x, xab); logits(d_x, 1, d_lg); { VF g = down(d_lg, T * 24); rep("mHC logits (mlp)", g, lgM, 24); logit_exact(xab, 1, g); }
  upl(d_lg, lgM); coeff(d_lg, 1); coef_check(lgM, 1); bnorm(d_x, d_gmlp, nm_mp, d_xn); rep("branch input + RMSNorm (mlp)", bf_down(d_xn, T * HID), xnM, HID);
  upl(d_xn, to_bf(xnM));
  if (l.mm) { const VF ugC = get("ug"), actC = get("act");
    linear(upg, d_xn, HID, d_ug, 16384, nullptr, false); rep("up/gate projection 3072->16384 (W8A8)", bf_down(d_ug, T * 16384), ugC, 16384);
    upl(d_ug, to_bf(ugC)); swiglu(d_ug, 16384, d_act, 8192, 8192); rep("interleaved SwiGLU7", bf_down(d_act, T * 8192), actC, 8192);
    upl(d_act, to_bf(actC)); linear(dwn, d_act, 8192, d_bout, HID, nullptr, false); rep("down projection 8192->3072 (W8A8)", bf_down(d_bout, T * HID), boutM, HID); }
  else { const VF minC = get("moe_in"), moutC = get("moe_out"), routedC = get("routed"), sharedC = get("shared"), specC = get("specific");
    linear(split, d_xn, HID, d_min, HID, nullptr, false); rep("split linear (W8A8)", bf_down(d_min, T * HID), minC, HID);
    upl(d_min, to_bf(minC)); moe(d_min, d_mout, nullptr, nullptr); route_cmp(selC, probC); rep("routed experts, GPU routing (12 heads, fused W8A8)", bf_down(d_mout, T * HID), moutC, HID);
    moe(d_min, d_mout, &selC, &probC); rep("routed experts, CPU routing decisions", bf_down(d_mout, T * HID), moutC, HID);
    upl(d_mout, to_bf(moutC)); linear(merge, d_mout, HID, d_bout, HID, nullptr, false); rep("merge linear (W8A8)", bf_down(d_bout, T * HID), routedC, HID);
    linear(sh1, d_xn, HID, d_h1, 2560, nullptr, false); swiglu(d_h1, 2560, d_a1, 1280, 1280); linear(sh2, d_a1, 1280, d_tmp, HID, nullptr, false); rep("shared expert (fc1, SwiGLU7, fc2)", bf_down(d_tmp, T * HID), sharedC, HID);
    linear(ms1, d_xn, HID, d_h1, 2560, nullptr, false); swiglu(d_h1, 2560, d_a1, 1280, 1280); linear(ms2, d_a1, 1280, d_tmp, HID, nullptr, false); rep("modality-specific shared expert", bf_down(d_tmp, T * HID), specC, HID);
    linear(merge, d_mout, HID, d_bout, HID, nullptr, false); linear(sh1, d_xn, HID, d_h1, 2560, nullptr, false); swiglu(d_h1, 2560, d_a1, 1280, 1280); linear(sh2, d_a1, 1280, d_bout, HID, nullptr, true);
    linear(ms1, d_xn, HID, d_h1, 2560, nullptr, false); swiglu(d_h1, 2560, d_a1, 1280, 1280); linear(ms2, d_a1, 1280, d_bout, HID, nullptr, true); rep("MLP branch sum (accumulating epilogue)", bf_down(d_bout, T * HID), boutM, HID); }
  upl(d_x, xab); upl(d_bout, to_bf(boutM)); connect(d_x, d_bout); rep("mHC connect (mlp), in place", bf_down(d_x, T * WIDTH), xM, WIDTH);
  // ------------------------------------------------------------------ chained layer
  for (int i8 = 1; i8 >= 0; --i8) { upl(d_x, xb); std::vector<std::pair<const char*, double>> tms;
    auto st = [&](const char* nm, auto f) { CHECK(hipDeviceSynchronize()); const double t0 = now_ms(); f(); CHECK(hipDeviceSynchronize()); tms.push_back({nm, now_ms() - t0}); };
    st("mHC logits/coef/branch norm", [&] { logits(d_x, 0, d_lg); coeff(d_lg, 0); bnorm(d_x, d_gattn, nm_ap, d_xn); });
    st("gates + QKV", [&] { gates(d_xn, d_g); linear(qkv, d_xn, HID, d_qkv, 3 * HID, nullptr, false); });
    st("qk norm + RoPE", [&] { qknorm(d_qkv, d_Q, d_K); });
    st(i8 ? "attention INT8" : "attention bf16", [&] { if (i8) attn_i8(d_Q, d_K, d_qkv + 2 * HID, d_att); else attn_bf(d_Q, d_K, d_qkv + 2 * HID, d_att); });
    st("gate + proj", [&] { linear(proj, d_att, HID, d_bout, HID, d_g, false); });
    st("connect", [&] { connect(d_x, d_bout); });
    const VF ba = bf_down(d_bout, T * HID), xa = bf_down(d_x, T * WIDTH);
    st("mHC logits/coef/branch norm", [&] { logits(d_x, 1, d_lg); coeff(d_lg, 1); bnorm(d_x, d_gmlp, nm_mp, d_xn); });
    if (l.mm) { st("up/gate + SwiGLU + down", [&] { linear(upg, d_xn, HID, d_ug, 16384, nullptr, false); swiglu(d_ug, 16384, d_act, 8192, 8192); linear(dwn, d_act, 8192, d_bout, HID, nullptr, false); }); }
    else { st("split", [&] { linear(split, d_xn, HID, d_min, HID, nullptr, false); }); st("routing + experts x12 heads", [&] { moe(d_min, d_mout, nullptr, nullptr); });
      st("merge + shared + specific", [&] { linear(merge, d_mout, HID, d_bout, HID, nullptr, false); linear(sh1, d_xn, HID, d_h1, 2560, nullptr, false); swiglu(d_h1, 2560, d_a1, 1280, 1280); linear(sh2, d_a1, 1280, d_bout, HID, nullptr, true);
        linear(ms1, d_xn, HID, d_h1, 2560, nullptr, false); swiglu(d_h1, 2560, d_a1, 1280, 1280); linear(ms2, d_a1, 1280, d_bout, HID, nullptr, true); }); }
    const VF bm = bf_down(d_bout, T * HID); st("connect", [&] { connect(d_x, d_bout); });
    printf("== whole layer chained on the GPU (%s attention): only x_in comes from the CPU reference ==\n", i8 ? "INT8" : "bf16");
    rep("attention branch output", ba, boutA, HID); rep("stream state after attention", xa, xA, WIDTH); if (!l.mm) route_cmp(selC, probC); rep("MLP branch output", bm, boutM, HID); rep("stream state after the layer", bf_down(d_x, T * WIDTH), xM, WIDTH);
    double tot = 0; printf("  time at %ld tokens (ms, one GPU, all 24 heads):", T); for (auto& p : tms) { printf(" %s %.2f |", p.first, p.second); tot += p.second; } printf(" TOTAL %.2f\n", tot); fflush(stdout); }
  // ------------------------------------------------------------------ v2: fused sweeps, group scales, SwiGLU epilogue
  // env PHI_P=1|2: bf16 parts of the mHC logit weights (default 2). env GS_SOME=1: per-(row, group) activation scales only where the
  // input is uneven across groups (output projection, merge); default: everywhere.
  const int PHP = getenv("PHI_P") ? atoi(getenv("PHI_P")) : 2; const bool gs_all = !getenv("GS_SOME");
  __bf16* d_phi2[2][3] = {};
  for (int b = 0; b < 2; ++b) for (int m = 0; m < nm_mhc; ++m) { std::vector<__bf16> o((size_t)48 * PHP * 4 * 24 * 64);
    for (int cb = 0; cb < 48; ++cb) for (int st = 0; st < 4; ++st) for (int n = 0; n < 24; ++n) for (int k = 0; k < 64; ++k) { const float w = phiF[b][m][(size_t)n * WIDTH + st * HID + cb * 64 + k]; const __bf16 hi = (__bf16)w, mid = (__bf16)(w - (float)hi); const __bf16 part[2] = {hi, mid};
      for (int pp = 0; pp < PHP; ++pp) o[((((size_t)cb * PHP + pp) * 4 + st) * 24 + n) * 64 + k] = part[pp]; }
    d_phi2[b][m] = dup(o); }
  int8_t *d_Xq = dalloc<int8_t>((size_t)(T + 768) * HID), *d_q2 = dalloc<int8_t>((size_t)(T + 768) * 8192); float *d_xg = dalloc<float>(T * 12), *d_xg2 = dalloc<float>(T * 32);
  auto tbase = [&](long m, int bmr) { long o = 0; for (int i = 0; i < m; ++i) o += (GN[i] + bmr - 1) / bmr * bmr; return o; };   // per-modality tile regions
  auto mods = [&] { std::vector<std::array<long, 3>> r; long off = 0; for (int m = 0; m < 3; ++m) { if (GN[m]) r.push_back({(long)m, off, GN[m]}); off += GN[m]; } return r; };
  auto gemm2 = [&](const Lin& Ln, const int8_t* q, const float* xsg, __bf16* c, long ldc, bool acc, bool sg, bool gs) { const int G = gs ? Ln.K / 256 : 1, bmr = gs ? 128 : 256;
    for (auto [m, off, n] : mods()) { const int wi = Ln.nmod == 1 ? 0 : (int)m; g8::GemmArgs a{q + tbase(m, bmr) * Ln.K, Ln.w[wi], xsg + off * G, Ln.ws[wi], c + off * ldc, (int)n, Ln.N, Ln.K, ldc};
      if (gs) { if (sg) { if (acc) g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 1, 1, 1>(a); else g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 1>(a); } else { if (acc) g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 1, 1, 0>(a); else g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 0>(a); } }
      else { if (sg) { if (acc) g8::launch_gemm_v3<4, 4, 4, 4, 0, 0, 1, 1, 0, 1>(a); else g8::launch_gemm_v3<4, 4, 4, 4, 0, 0, 1, 0, 0, 1>(a); } else { if (acc) g8::launch_gemm_v3<4, 4, 4, 4, 0, 0, 1, 1, 0, 0>(a); else g8::launch_gemm_v3<4, 4, 4, 4, 0, 0, 1, 0, 0, 0>(a); } } } };
  auto quant2 = [&](const __bf16* x, long ldx, int K, const float* gate, bool gs) { const int G = gs ? K / 256 : 1, bmr = gs ? 128 : 256; const unsigned nth = K == 3072 ? 32 : ((K / 256 + 7) / 8) * 32;
    for (auto [m, off, n] : mods()) { const float* gp = gate ? gate + off * 24 : nullptr; int8_t* qo = d_q2 + tbase(m, bmr) * K; float* so = d_xg2 + off * G; const __bf16* xi = x + off * ldx;
      if (K == 3072) { if (gs) g8::rotq8<12, 1><<<(unsigned)n, 32>>>(xi, qo, so, K, ldx, bmr, gp); else g8::rotq8<12, 0><<<(unsigned)n, 32>>>(xi, qo, so, K, ldx, bmr, gp); }
      else { if (gs) g8::rotq8<8, 1><<<(unsigned)n, nth>>>(xi, qo, so, K, ldx, bmr, gp); else g8::rotq8<8, 0><<<(unsigned)n, nth>>>(xi, qo, so, K, ldx, bmr, gp); } } };
  auto binq = [&](const float* gain, int nmod, __bf16* xn, bool gs) { const int bmr = gs ? 128 : 256, G = gs ? 12 : 1;
    for (auto [m, off, n] : mods()) { const float* gp = gain + (nmod == 1 ? 0 : m) * HID; __bf16* xo = xn ? xn + off * HID : nullptr; int8_t* qo = d_Xq + tbase(m, bmr) * HID;
      if (gs) lk::bin_rotq8<1><<<(unsigned)((n + 7) / 8), 256>>>(d_x + off * WIDTH, d_coef + off * 24, gp, qo, d_xg + off * G, xo, (int)n, EPS, bmr); else lk::bin_rotq8<0><<<(unsigned)((n + 7) / 8), 256>>>(d_x + off * WIDTH, d_coef + off * 24, gp, qo, d_xg + off * G, xo, (int)n, EPS, bmr); } };
  auto step = [&](const __bf16* bout, int b) { for (auto [m, off, n] : ranges(nm_mhc)) { __bf16* xo = d_x + off * WIDTH; const __bf16* bo = bout ? bout + off * HID : nullptr; const unsigned gr = (unsigned)((n + lk::MS_BM - 1) / lk::MS_BM);
      if (PHP == 1) lk::mhc_step<1><<<gr, lk::MS_NTH>>>(xo, bo, d_coef + off * 24, d_phi2[b][m], d_par[b], d_r + off, (int)n, EPS); else lk::mhc_step<2><<<gr, lk::MS_NTH>>>(xo, bo, d_coef + off * 24, d_phi2[b][m], d_par[b], d_r + off, (int)n, EPS); } };
  auto attn2 = [&](__bf16* o) { const __bf16* V = d_qkv + 2 * HID;
    lk::qk_prep_i8<<<dim3(Spad / 16, 24, 1), 512>>>(d_qkv, d_qkv + HID, 3 * HID, d_qn, d_kn, d_rc, d_rs, d_q8, d_sq, d_k8, d_ksc, (int)T, Spad, nm_qk, (int)GN[0], (int)GN[1], EPS);
    CHECK(hipMemsetAsync(d_vm, 0, 24 * 128 * 4, 0)); aq8::vmax_kernel<<<dim3(64, 24, 1), 128>>>(V, d_vm, (int)T, 24, 3 * HID, 0); aq8::quant_vt_i8<<<dim3(Spad / 64, 24, 1), 256>>>(V, d_vm, d_vt8, (int)T, Spad, 24, 3 * HID, 0);
    aq8::Args4 a{d_q8, d_k8, d_sq, d_ksc, d_vt8, d_vm, d_sink, o, d_lse, (int)T, Spad, 24, 0, HID, scale}; aq8::attn_fwd_q8v5<<<dim3((unsigned)((T + aq8::BM - 1) / aq8::BM), 24, 1), aq8::NT>>>(a); };
  auto host_coefs = [&](const VF& lg, int b) { VF c(T * 24); const float ms = 1.0f / std::sqrt((float)WIDTH);
    for (long n = 0; n < T; ++n) { float M[4][4], mxv = -1e30f; for (int s = 0; s < 4; ++s) { c[n * 24 + s] = sigm(l.a_pre[b] * ms * lg[n * 24 + s] + l.b_pre[b][s]); c[n * 24 + 4 + s] = 2.0f * sigm(l.a_post[b] * ms * lg[n * 24 + 4 + s] + l.b_post[b][s]); }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { M[i][j] = l.a_res[b] * ms * lg[n * 24 + 8 + i * 4 + j] + l.b_res[b][i * 4 + j]; mxv = std::max(mxv, M[i][j]); }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = std::exp(M[i][j] - mxv);
      for (int it = 0; it < SINKHORN_IT; ++it) { for (int j = 0; j < 4; ++j) { float cs = 0; for (int i = 0; i < 4; ++i) cs += M[i][j]; for (int i = 0; i < 4; ++i) M[i][j] /= (cs + 1e-12f); }
        for (int i = 0; i < 4; ++i) { float rs = 0; for (int j = 0; j < 4; ++j) rs += M[i][j]; for (int j = 0; j < 4; ++j) M[i][j] /= (rs + 1e-12f); } }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[n * 24 + 8 + i * 4 + j] = M[i][j]; } return c; };
  auto cmp_coef = [&](const char* nm, const VF& ref) { VF c = down(d_coef, T * 24); double mx = 0, s2 = 0; for (size_t i = 0; i < c.size(); ++i) { const double e = (double)c[i] - ref[i]; mx = std::max(mx, std::fabs(e)); s2 += e * e; }
    printf("  %-50s coefficients vs CPU (fp32 state): max |diff| %.2e, rms %.2e\n", nm, mx, std::sqrt(s2 / c.size())); };
  const VF cfA = host_coefs(lgA, 0), cfM = host_coefs(lgM, 1); const bool gx = gs_all;
  printf("== v2 fused kernels, teacher-forced (mHC weights in %d bf16 part%s; group scales %s) ==\n", PHP, PHP > 1 ? "s" : "", gs_all ? "on every linear" : "on proj and merge only");
  upl(d_x, xb); step(nullptr, 0); cmp_coef("mhc_step, no connect (attn)", cfA);
  upl(d_coef, cfA); binq(d_gattn, nm_ap, d_xn, gx); rep("bin_rotq8: bf16 copy of the normalised input", bf_down(d_xn, T * HID), xnA, HID);
  gemm2(qkv, d_Xq, d_xg, d_qkv, 3 * HID, false, false, gx); rep("QKV from the bin_rotq8 codes", bf_down(d_qkv, T * 3 * HID), qkvC, 3 * HID);
  upl(d_qkv, to_bf(qkvC)); attn2(d_att); rep("qk_prep_i8 + INT8 attention (gate applied)", gated(bf_down(d_att, T * HID)), attC, HID);
  { VF pre(attC); for (long t = 0; t < T; ++t) for (int h = 0; h < HEADS; ++h) { const float sg = sigm(gatesC[t * HEADS + h]); for (int d = 0; d < HDIM; ++d) pre[t * HID + h * HDIM + d] = sg > 1e-4f ? pre[t * HID + h * HDIM + d] / sg : 0.0f; }
    upl(d_att, to_bf(pre)); upl(d_g, gatesC); quant2(d_att, HID, HID, d_g, true); gemm2(proj, d_q2, d_xg2, d_bout, HID, false, false, true); rep("gate + output projection, group scales", bf_down(d_bout, T * HID), boutA, HID); }
  upl(d_x, xb); upl(d_bout, to_bf(boutA)); upl(d_coef, cfA); step(d_bout, 1); rep("mhc_step: connect (attn) ...", bf_down(d_x, T * WIDTH), xA, WIDTH); cmp_coef("mhc_step: ... + next logits/coefficients (mlp)", cfM);
  upl(d_x, xab); upl(d_coef, cfM); binq(d_gmlp, nm_mp, nullptr, gx);
  if (l.mm) { const VF actC = get("act");
    gemm2(upg, d_Xq, d_xg, d_act, 8192, false, true, gx); rep("up/gate projection with SwiGLU7 epilogue", bf_down(d_act, T * 8192), actC, 8192);
    upl(d_act, to_bf(actC)); quant2(d_act, 8192, 8192, nullptr, gx); gemm2(dwn, d_q2, d_xg2, d_bout, HID, false, false, gx); rep("down projection", bf_down(d_bout, T * HID), boutM, HID); }
  else { const VF minC = get("moe_in"), moutC = get("moe_out"), routedC = get("routed"), sharedC = get("shared"), specC = get("specific");
    gemm2(split, d_Xq, d_xg, d_min, HID, false, false, gx); rep("split linear from the bin_rotq8 codes", bf_down(d_min, T * HID), minC, HID);
    upl(d_mout, to_bf(moutC)); quant2(d_mout, HID, HID, nullptr, true); gemm2(merge, d_q2, d_xg2, d_bout, HID, false, false, true); rep("merge linear, group scales", bf_down(d_bout, T * HID), routedC, HID);
    gemm2(sh1, d_Xq, d_xg, d_a1, 1280, false, true, gx); quant2(d_a1, 1280, 1280, nullptr, gx); gemm2(sh2, d_q2, d_xg2, d_tmp, HID, false, false, gx); rep("shared expert (SwiGLU7 epilogue)", bf_down(d_tmp, T * HID), sharedC, HID);
    gemm2(ms1, d_Xq, d_xg, d_a1, 1280, false, true, gx); quant2(d_a1, 1280, 1280, nullptr, gx); gemm2(ms2, d_q2, d_xg2, d_tmp, HID, false, false, gx); rep("modality-specific shared expert", bf_down(d_tmp, T * HID), specC, HID);
    quant2(d_mout, HID, HID, nullptr, true); gemm2(merge, d_q2, d_xg2, d_bout, HID, false, false, true); gemm2(sh1, d_Xq, d_xg, d_a1, 1280, false, true, gx); quant2(d_a1, 1280, 1280, nullptr, gx); gemm2(sh2, d_q2, d_xg2, d_bout, HID, true, false, gx);
    gemm2(ms1, d_Xq, d_xg, d_a1, 1280, false, true, gx); quant2(d_a1, 1280, 1280, nullptr, gx); gemm2(ms2, d_q2, d_xg2, d_bout, HID, true, false, gx); rep("MLP branch sum", bf_down(d_bout, T * HID), boutM, HID); }
  upl(d_x, xab); upl(d_bout, to_bf(boutM)); upl(d_coef, cfM); step(d_bout, 0); rep("mhc_step: connect (mlp)", bf_down(d_x, T * WIDTH), xM, WIDTH);
  { upl(d_x, xb); std::vector<std::pair<const char*, double>> tms;
    auto st = [&](const char* nm, auto f) { CHECK(hipDeviceSynchronize()); const double t0 = now_ms(); f(); CHECK(hipDeviceSynchronize()); tms.push_back({nm, now_ms() - t0}); };
    st("mhc_step", [&] { step(nullptr, 0); });
    st("bin_rotq8 + gates + QKV", [&] { binq(d_gattn, nm_ap, d_xn, gx); gates(d_xn, d_g); gemm2(qkv, d_Xq, d_xg, d_qkv, 3 * HID, false, false, gx); });
    st("qk/v prep + attention INT8", [&] { attn2(d_att); });
    st("gate + proj", [&] { quant2(d_att, HID, HID, d_g, true); gemm2(proj, d_q2, d_xg2, d_bout, HID, false, false, true); });
    const VF ba = bf_down(d_bout, T * HID);
    st("mhc_step (connect + next coef)", [&] { step(d_bout, 1); });
    const VF xa = bf_down(d_x, T * WIDTH);
    st("bin_rotq8", [&] { binq(d_gmlp, nm_mp, nullptr, gx); });
    if (l.mm) st("up/gate(SwiGLU) + down", [&] { gemm2(upg, d_Xq, d_xg, d_act, 8192, false, true, gx); quant2(d_act, 8192, 8192, nullptr, gx); gemm2(dwn, d_q2, d_xg2, d_bout, HID, false, false, gx); });
    else { st("split", [&] { gemm2(split, d_Xq, d_xg, d_min, HID, false, false, gx); }); st("routing + experts x12 heads", [&] { moe(d_min, d_mout, nullptr, nullptr); });
      st("merge + shared + specific", [&] { quant2(d_mout, HID, HID, nullptr, true); gemm2(merge, d_q2, d_xg2, d_bout, HID, false, false, true); gemm2(sh1, d_Xq, d_xg, d_a1, 1280, false, true, gx); quant2(d_a1, 1280, 1280, nullptr, gx); gemm2(sh2, d_q2, d_xg2, d_bout, HID, true, false, gx);
        gemm2(ms1, d_Xq, d_xg, d_a1, 1280, false, true, gx); quant2(d_a1, 1280, 1280, nullptr, gx); gemm2(ms2, d_q2, d_xg2, d_bout, HID, true, false, gx); }); }
    const VF bm = bf_down(d_bout, T * HID); st("mhc_step (connect)", [&] { step(d_bout, 0); });
    printf("== v2 whole layer chained on the GPU (INT8 attention): only x_in comes from the CPU reference ==\n");
    rep("attention branch output", ba, boutA, HID); rep("stream state after attention", xa, xA, WIDTH); if (!l.mm) route_cmp(selC, probC); rep("MLP branch output", bm, boutM, HID); rep("stream state after the layer", bf_down(d_x, T * WIDTH), xM, WIDTH);
    double tot = 0; printf("  time at %ld tokens (ms, one GPU, all 24 heads):", T); for (auto& pr : tms) { printf(" %s %.2f |", pr.first, pr.second); tot += pr.second; } printf(" TOTAL %.2f\n", tot); fflush(stdout); }
  // ------------------------------------------------------------------ adapters
  if (argc >= 5) { mref::SafetensorsFile FF(argv[3]), FC(argv[4]); Adapters A = load_adapters(W); const long Nv = GN[0], La = GN[1], Lt = GN[2];
    printf("== adapters ==\n");
    auto fold = [&](const VF& gain, const VF& w, int N) { VF o((size_t)N * WIDTH); for (int c = 0; c < N; ++c) for (int k = 0; k < WIDTH; ++k) o[(size_t)c * WIDTH + k] = (gain[k] + 1.0f) * w[(size_t)c * WIDTH + k]; return o; };
    const VF xf = getf(FF, "x_final"), ov = getf(FF, "out.video"), oa = getf(FF, "out.audio"); upl(d_x, to_bf(xf));
    __bf16 *d_wlv = dup(tile_small(fold(A.nv, A.lv, 48), 48, WIDTH, 3)), *d_wla = dup(tile_small(fold(A.na, A.la, 64), 64, WIDTH, 3)); float *d_ov = dalloc<float>(Nv * 48), *d_oa = dalloc<float>(La * 64);
    lk::row_rms<<<(unsigned)((T + 7) / 8), 256>>>(d_x, WIDTH, d_r, (int)T, WIDTH, EPS);
    lk::smalln_gemm<<<(unsigned)((Nv + 127) / 128), lk::SN_NTH>>>(d_x, WIDTH, d_wlv, 3, d_r, d_ov, 48, (int)Nv, 48, WIDTH); lk::smalln_gemm<<<(unsigned)((La + 127) / 128), lk::SN_NTH>>>(d_x + Nv * WIDTH, WIDTH, d_wla, 3, d_r + Nv, d_oa, 64, (int)La, 64, WIDTH);
    const VF gv = down(d_ov, Nv * 48), ga = down(d_oa, La * 64); double dv = 0, rv = 0, da = 0, ra = 0;
    for (long t = 0; t < Nv; ++t) for (int c = 0; c < 48; ++c) { const double e = (double)gv[t * 48 + c] - ov[c * Nv + t]; dv += e * e; rv += (double)ov[c * Nv + t] * ov[c * Nv + t]; }
    for (long t = 0; t < La; ++t) for (int c = 0; c < 64; ++c) { const double e = (double)ga[t * 64 + c] - oa[c * La + t]; da += e * e; ra += (double)oa[c * La + t] * oa[c * La + t]; }
    printf("  post-adapter (final RMSNorm + linear, bf16 state in, fp32 velocity out): rel err %% video %.4f | audio %.4f\n", 100 * std::sqrt(dv / rv), 100 * std::sqrt(da / ra));
    if (L == 0) { const VF vid = getf(FF, "in.video"), aud = getf(FF, "in.audio"), cond = getf(FC, "cond"); VF vin(Nv * 48), ain(La * 64);
      for (long t = 0; t < Nv; ++t) for (int c = 0; c < 48; ++c) vin[t * 48 + c] = vid[c * Nv + t]; for (long t = 0; t < La; ++t) for (int c = 0; c < 64; ++c) ain[t * 64 + c] = aud[c * La + t];
      auto tr = [&](const VF& w, int K) { VF o((size_t)K * WIDTH); for (int n = 0; n < WIDTH; ++n) for (int k = 0; k < K; ++k) o[(size_t)k * WIDTH + n] = w[(size_t)n * K + k]; return o; };
      const float sigma = (float)atof(F.meta.at("sigma").c_str()), tt = (float)(std::trunc((double)(sigma * 1000.0f)) / 1000.0), pos = tt * 1000.0f; VF te(64), te0(64);
      for (int i = 0; i < 32; ++i) { const float fq = std::exp(-std::log(10000.0f) * (float)i / 32), arg = pos * fq; te[i] = std::cos(arg); te[32 + i] = std::sin(arg); te0[i] = 1.0f; te0[32 + i] = 0.0f; }
      float *d_vin = dup(vin), *d_ain = dup(ain), *d_txt = dup(cond), *d_wtv = dup(tr(A.vw, 48)), *d_wta = dup(tr(A.aw, 64)), *d_wtt = dup(tr(A.tw, 5120)), *d_vb = dup(A.vb), *d_ab = dup(A.ab), *d_tb = dup(A.tb), *d_te = dup(te), *d_te0 = dup(te0);
      lk::pre_adapter<<<(unsigned)((Nv * (WIDTH / 8) + 255) / 256), 256>>>(d_vin, d_wtv, d_vb, d_te, d_x, (int)Nv, 48); lk::pre_adapter<<<(unsigned)((La * (WIDTH / 8) + 255) / 256), 256>>>(d_ain, d_wta, d_ab, d_te, d_x + Nv * WIDTH, (int)La, 64);
      lk::pre_adapter<<<(unsigned)((Lt * (WIDTH / 8) + 255) / 256), 256>>>(d_txt, d_wtt, d_tb, d_te0, d_x + (Nv + La) * WIDTH, (int)Lt, 5120);
      rep("pre-adapter (embedders + time embedding)", bf_down(d_x, T * WIDTH), x_in, WIDTH); } }
  // ------------------------------------------------------------------ glue kernels at full size
  if (const char* bt = getenv("LAYER_BENCH_T")) { const long TB = atol(bt), TBt = (TB + 255) / 256 * 256; printf("== glue kernels at %ld tokens (one GPU, random data, mean of 5) ==\n", TB);
    std::vector<__bf16> blk(1 << 20); std::mt19937 rg(5); std::normal_distribution<float> nd(0, 1); for (auto& v : blk) v = (__bf16)nd(rg);
    auto rnd = [&](size_t n) { __bf16* d = dalloc<__bf16>(n); std::vector<__bf16> h(n); for (size_t i = 0; i < n; i += blk.size()) memcpy(&h[i], blk.data(), std::min(blk.size(), n - i) * 2); CHECK(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice)); return d; };
    __bf16 *bx = rnd(TB * WIDTH), *bxn = rnd(TB * HID), *bqkv = rnd(TB * 3 * HID), *bQ = dalloc<__bf16>(TB * HID), *bK = dalloc<__bf16>(TB * HID), *bbo = rnd(TB * HID), *bh1 = rnd(TB * 2560), *ba1 = dalloc<__bf16>(TB * 1280), *bug = rnd(TB * 16384), *bact = dalloc<__bf16>(TB * 8192);
    float *br = dalloc<float>(TB), *blg = dalloc<float>(TB * 24), *bcf = dalloc<float>(TB * 24), *bg = dalloc<float>(TB * 24), *bxs = dalloc<float>(TBt); VF cs(TB * 48); for (auto& v : cs) v = std::cos(nd(rg)); float *brc = dup(cs), *brs = dup(cs); int8_t* bq = dalloc<int8_t>((size_t)TBt * HID);
    auto bench = [&](const char* nm, auto f) { f(); CHECK(hipDeviceSynchronize()); CHECK(hipGetLastError()); const double t0 = now_ms(); for (int r = 0; r < 5; ++r) f(); CHECK(hipDeviceSynchronize()); const double ms = (now_ms() - t0) / 5; printf("  %-58s %8.3f ms\n", nm, ms); fflush(stdout); return ms; };
    const double t_rms = bench("row rms over 12288", [&] { lk::row_rms<<<(unsigned)((TB + 7) / 8), 256>>>(bx, WIDTH, br, (int)TB, WIDTH, EPS); });
    const double t_lg = bench("mHC logits: [T,12288] x [24,12288], 3 bf16 parts", [&] { lk::smalln_gemm<<<(unsigned)((TB + 127) / 128), lk::SN_NTH>>>(bx, WIDTH, d_phi[0][0], 3, br, blg, 24, (int)TB, 24, WIDTH); });
    const double t_cf = bench("mHC coefficients (sigmoid, Sinkhorn x20)", [&] { lk::mhc_coeff<<<(unsigned)((TB + 255) / 256), 256>>>(blg, d_par[0], bcf, (int)TB); });
    const double t_bn = bench("branch input (4 streams -> 1) + RMSNorm", [&] { lk::branch_in_norm<<<(unsigned)((TB + 7) / 8), 256>>>(bx, bcf, d_gattn, bxn, (int)TB, 1, (int)TB, 0, EPS); });
    const double t_cn = bench("mHC connect (4x4 mix + branch output, in place)", [&] { lk::mhc_connect<<<(unsigned)((TB + 7) / 8), 256>>>(bx, bbo, bcf, (int)TB); });
    const double t_g = bench("gate logits: [T,3072] x [24,3072]", [&] { lk::smalln_gemm<<<(unsigned)((TB + 127) / 128), lk::SN_NTH>>>(bxn, HID, d_wg[0], 1, nullptr, bg, 24, (int)TB, 24, HID); });
    const double t_qk = bench("q/k per-head RMSNorm + RoPE", [&] { lk::qk_norm_rope<<<(unsigned)((TB * 48 + 7) / 8), 256>>>(bqkv, d_qn, d_kn, brc, brs, bQ, bK, (int)TB, 1, (int)TB, 0, EPS); });
    const double t_s1 = bench("interleaved SwiGLU7, 2560 -> 1280 (shared experts)", [&] { lk::swiglu_il<<<(unsigned)((TB * 160 + 255) / 256), 256>>>(bh1, 2560, ba1, 1280, (int)TB, 1280); });
    const double t_s8 = bench("interleaved SwiGLU7, 16384 -> 8192 (dense layers)", [&] { lk::swiglu_il<<<(unsigned)((TB * 1024 + 255) / 256), 256>>>(bug, 16384, bact, 8192, (int)TB, 8192); });
    const double t_rq = bench("rotate + quantise 3072 (reference, no gate)", [&] { g8::rotq8<12><<<(unsigned)TB, 32>>>(bxn, bq, bxs, HID, HID, 256, nullptr); });
    const double t_rg = bench("rotate + quantise 3072 with the attention gate", [&] { g8::rotq8<12><<<(unsigned)TB, 32>>>(bxn, bq, bxs, HID, HID, 256, bg); });
    const int SpB = (int)((TB + 63) / 64 * 64); int8_t *bq8 = dalloc<int8_t>((size_t)24 * TB * 128), *bk8 = dalloc<int8_t>((size_t)24 * SpB * 128), *bXq = dalloc<int8_t>((size_t)TBt * HID); float *bsq = dalloc<float>((size_t)24 * TB), *bksc = dalloc<float>((size_t)24 * (SpB / 16)), *bxg = dalloc<float>(TB * 12);
    const double t_qr = bench("INT8 prep of Q (aq8::quant_rows_i8, Hadamard)", [&] { aq8::quant_rows_i8<<<dim3((unsigned)((TB + 7) / 8), 24, 1), 256>>>(bQ, bq8, bsq, (int)TB, 24, HID, 0, 1); });
    const double t_qkq = bench("INT8 prep of K (aq8::quant_k_g16, Hadamard)", [&] { aq8::quant_k_g16<<<dim3(SpB / 16, 24, 1), 512>>>(bK, bk8, bksc, (int)TB, SpB, 24, HID, 0, 1); });
    const double v1 = 2 * (t_rms + t_lg + t_cf + t_bn + t_cn) + t_g + t_qk + 2 * t_s1 + (t_rg - t_rq) + 4 * t_rq + t_qr + t_qkq;
    printf("  v1 glue per MoE layer = 2 x (rms + logits + coef + branch norm + connect) + gates + qk norm/RoPE + Q/K INT8 prep + 2 x SwiGLU(1280)\n                          + 4 input quantisers (QKV, split, shared fc1, modality fc1) = %.2f ms\n", v1);
    printf("  -- v2 --\n");
    const double t_st1 = bench("mhc_step<1 part>: connect + rms + logits + coefficients", [&] { lk::mhc_step<1><<<(unsigned)((TB + 63) / 64), lk::MS_NTH>>>(bx, bbo, bcf, d_phi2[0][0], d_par[0], br, (int)TB, EPS); });
    const double t_st2 = PHP == 2 ? bench("mhc_step<2 parts>: connect + rms + logits + coefficients", [&] { lk::mhc_step<2><<<(unsigned)((TB + 63) / 64), lk::MS_NTH>>>(bx, bbo, bcf, d_phi2[0][0], d_par[0], br, (int)TB, EPS); }) : t_st1;
    const double t_bq1 = bench("bin_rotq8: branch input + norm + rotate + INT8 (group)", [&] { lk::bin_rotq8<1><<<(unsigned)((TB + 7) / 8), 256>>>(bx, bcf, d_gattn, bXq, bxg, nullptr, (int)TB, EPS, 128); });
    const double t_bq0 = bench("bin_rotq8: same, per-row scale", [&] { lk::bin_rotq8<0><<<(unsigned)((TB + 7) / 8), 256>>>(bx, bcf, d_gattn, bXq, bxg, nullptr, (int)TB, EPS, 256); });
    const double t_bqx = bench("bin_rotq8: group scales + bf16 copy (attention side)", [&] { lk::bin_rotq8<1><<<(unsigned)((TB + 7) / 8), 256>>>(bx, bcf, d_gattn, bXq, bxg, bxn, (int)TB, EPS, 128); });
    const double t_qp = bench("qk_prep_i8: q/k norm + RoPE + Hadamard + INT8", [&] { lk::qk_prep_i8<<<dim3(SpB / 16, 24, 1), 512>>>(bqkv, bqkv + HID, 3 * HID, d_qn, d_kn, brc, brs, bq8, bsq, bk8, bksc, (int)TB, SpB, 1, (int)TB, 0, EPS); });
    bench("rotate + quantise 3072, group scales, with gate", [&] { g8::rotq8<12, 1><<<(unsigned)TB, 32>>>(bxn, bq, bxg, HID, HID, 128, bg); });
    const double v2 = (PHP == 2 ? t_st2 : t_st1) * 2 + t_bqx + t_bq1 + t_g + t_qp; (void)t_bq0;
    printf("  v2 glue per MoE layer = 2 x mhc_step + 2 x bin_rotq8 + gates + qk_prep_i8 (SwiGLU in the GEMM epilogue) = %.2f ms  (v1 %.2f ms, %.1fx)\n", v2, v1, v1 / v2); }
  return 0; }
