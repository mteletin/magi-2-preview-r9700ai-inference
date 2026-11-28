// MAGI-2 single-GPU engine (G2). One forward = pre-adapter, 40 layers, post-adapter, on the kernels validated stage by stage in
// layer/layer_test.hip (C057-C059). Weight handling:
//   resident on the device, built once at start: every dense W8A8 linear (tiled INT8 + scales), mHC / norm / gate / router / adapter
//     tensors, expert scales (about 6.7 GB);
//   streamed per MoE layer: the three expert banks (3.02 GB raw INT8) straight from the mmapped checkpoint, rearranged into the
//     kernel layout on the device (gemm/repack_k.hpp). No converted copy exists on disk or in host RAM.
// State: x [T][4][3072] bf16, tokens ordered video | audio | text. See DESIGN-NOTES.md "Layer pipeline on the GPU (v2)".
#pragma once
#include "../layer/layer_k.hpp"
#include "../gemm/route_k.hpp"
#include "../gemm/repack_k.hpp"
#include "mref/magi2.hpp"
#include <array>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <string>
#include <atomic>
#include <thread>
namespace m2 {
using namespace mref::magi2;
typedef std::vector<float> VF;
inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// device allocations made while g_alloc_log points at a list are recorded there, so their owner can free them (per-job buffers of the server)
inline thread_local std::vector<void*>* g_alloc_log = nullptr;
template <class T> T* dalloc(size_t n) { T* p = nullptr; CHECK(hipMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); if (g_alloc_log) g_alloc_log->push_back(p); return p; }
template <class T> T* dup(const T* h, size_t n) { T* p = dalloc<T>(n); CHECK(hipMemcpy(p, h, n * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T> T* dup(const std::vector<T>& v) { return dup(v.data(), v.size()); }
template <class T> void upl(T* d, const std::vector<T>& v) { CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
template <class T> std::vector<T> down(const T* p, size_t n) { CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize()); std::vector<T> v(n); CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }
inline std::vector<__bf16> to_bf(const float* v, size_t n) { std::vector<__bf16> o(n); for (size_t i = 0; i < n; ++i) o[i] = (__bf16)v[i]; return o; }
inline VF bf_down(const __bf16* p, size_t n) { auto b = down(p, n); VF f(n); for (size_t i = 0; i < n; ++i) f[i] = (float)b[i]; return f; }
template <class F> void par_for(long n, F f) { const long nt = std::max(1L, std::min<long>(std::thread::hardware_concurrency(), n)); std::vector<std::thread> th; for (long i = 0; i < nt; ++i) th.emplace_back([=, &f] { for (long j = i; j < n; j += nt) f(j); }); for (auto& t : th) t.join(); }

struct Lin { int N = 0, K = 0, nmod = 0; int8_t* w[3] = {nullptr, nullptr, nullptr}; float* ws[3] = {nullptr, nullptr, nullptr}; };
struct DevLayer { bool mm = false; int nm_mhc = 1, nm_ap = 1, nm_mp = 1, nm_qk = 1, nm_g = 1; float *par[2] = {}, *gattn = nullptr, *gmlp = nullptr, *qn = nullptr, *kn = nullptr, *sink = nullptr; __bf16 *phi[2][3] = {}, *wg[3] = {};
  Lin qkv, proj, split, merge, sh1, sh2, ms1, ms2, upg, dwn; float *sg = nullptr, *su = nullptr, *sd = nullptr, *rb = nullptr; __bf16* wr = nullptr; const int8_t *hG = nullptr, *hU = nullptr, *hD = nullptr; };

constexpr int BMG = 128;   // GEMM M-tile of the group-scale kernel (2x4 wave tile, 4x4 waves)
constexpr size_t GUS = (size_t)moe8::GU_BLOCKS * moe8::GU_KB * 256 * 64, DNS = (size_t)moe8::DN_KB * 256 * 64, RSZ = (size_t)3 * 4 * 256 * 64, NEXP = (size_t)MOE_HEADS * EXPERTS;

struct Engine {
  mref::Checkpoint& ck; Weights W; std::vector<DevLayer> L; Adapters A; size_t resident_bytes = 0; int dev = 0;   // HIP device; every host thread using the engine calls hipSetDevice(dev) first
  // adapters
  float *d_wtv = nullptr, *d_wta = nullptr, *d_wtt = nullptr, *d_vb = nullptr, *d_ab = nullptr, *d_tb = nullptr, *d_te = nullptr, *d_te0 = nullptr; __bf16 *d_wlv = nullptr, *d_wla = nullptr;
  // layout + work buffers
  struct LayDev { long T, GN[3], Rp, Nc; int Spad, nt_max; float *d_rc, *d_rs; }; std::vector<LayDev> lays;   // token layouts (the cond and uncond prompts differ in text length)
  long T = 0, GN[3] = {0, 0, 0}, Rp = 0, NC = 0; int Spad = 0, nt_max = 0;   // NC: clip video tokens (GN[0] also counts reference-image rows)
  __bf16 *d_x = nullptr, *d_xn, *d_qkv, *d_att, *d_bout, *d_min, *d_mout, *d_a1, *d_act, *d_y;
  float *d_r, *d_coef, *d_g, *d_rc, *d_rs, *d_sq, *d_ksc, *d_lse, *d_score, *d_prob, *d_probp, *d_sx, *d_xg, *d_xg2, *d_vin, *d_ain, *d_txt, *d_ov, *d_oa;
  int8_t *d_Xq, *d_q2, *d_q8, *d_k8, *d_vt8, *d_xq; unsigned *d_vm, *d_cnt, *d_fill; int *d_sel, *d_ebase, *d_tile, *d_nt, *d_gather, *d_inv;
  // expert banks: one raw staging set, two kernel-layout slots (layer li uses slot li % 2 while the next MoE layer loads into the other)
  int8_t *d_rawG = nullptr, *d_rawU = nullptr, *d_rawD = nullptr, *d_wgu2[2] = {nullptr, nullptr}, *d_wd2[2] = {nullptr, nullptr}, *d_wgu = nullptr, *d_wd = nullptr; int slot_layer[2] = {-1, -1}, loading = -1;
  hipStream_t s2 = nullptr; std::thread loader; std::atomic<bool> load_done{true}; bool async_load = true; double t_load_wait = 0;
  int mh0 = 0, mhn = MOE_HEADS;   // MoE heads whose expert banks this engine loads (a TP4 rank owns 3 of the 12); set before build()
  size_t nexp() const { return (size_t)mhn * EXPERTS; }
  // expert cache: the first pin_gu.size() MoE layers keep their banks on the device in kernel layout (loaded once, never re-uploaded);
  // the other MoE layers go through the two rotating slots. Spare VRAM turned into fewer PCIe transfers per forward.
  std::vector<int8_t*> pin_gu, pin_dn; std::vector<int> pin_ok; int moe_idx[40];
  int8_t* hpin[40] = {};   // page-locked host copy [gate | up | down] of the banks of layers that are streamed: uploads from it are plain DMA
  bool timing = false; std::map<std::string, double> tm; std::vector<std::string> tm_order;

  explicit Engine(mref::Checkpoint& c, int device = 0) : ck(c), W(c), dev(device) { CHECK(hipSetDevice(dev)); }
  template <class F> void st(const char* nm, F f) { if (!timing) { f(); return; } CHECK(hipDeviceSynchronize()); const double t0 = now_ms(); f(); CHECK(hipDeviceSynchronize()); if (!tm.count(nm)) tm_order.push_back(nm); tm[nm] += now_ms() - t0; }
  template <class T> T* res(const std::vector<T>& v) { resident_bytes += v.size() * sizeof(T); return dup(v); }
  template <class T> T* res(const T* h, size_t n) { resident_bytes += n * sizeof(T); return dup(h, n); }

  // ------------------------------------------------------------------ resident weights
  std::vector<int8_t> tile_w(const QLin& q) { const long N = q.N, K = q.K, Nt = (N + 255) / 256 * 256; std::vector<int8_t> Wt((size_t)Nt * K, 0);
    par_for(N, [&](long n) { for (long k = 0; k < K; ++k) { const long kin = k % 256, kk = k - kin + 16 * (kin % 16) + kin / 16; Wt[((size_t)(n / 256) * (K / 64) + kk / 64) * (256 * 64) + (size_t)(n % 256) * 64 + kk % 64] = q.q[n * K + k]; } }); return Wt; }
  Lin make_lin(const std::vector<QLin>& qs) { Lin o; o.N = (int)qs[0].N; o.K = (int)qs[0].K; o.nmod = (int)qs.size(); for (size_t m = 0; m < qs.size(); ++m) { o.w[m] = res(tile_w(qs[m])); o.ws[m] = res(qs[m].s, (size_t)o.N); } return o; }
  static std::vector<__bf16> tile_small(const VF& Wn, int N, int K, int P) { std::vector<__bf16> o((size_t)(K / 64) * P * 64 * 64, (__bf16)0.0f);   // smalln_gemm weights [K/64][P][64][64]
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) { const float w = Wn[(size_t)n * K + k]; const __bf16 hi = (__bf16)w, mid = (__bf16)(w - (float)hi), lo = (__bf16)(w - (float)hi - (float)mid); const __bf16 part[3] = {hi, mid, lo};
      for (int p = 0; p < P; ++p) o[(((size_t)(k / 64) * P + p) * 64 + n) * 64 + k % 64] = part[p]; } return o; }
  static VF plus1(VF v) { for (auto& x : v) x += 1.0f; return v; }
  void build_layer(int li) { LayerW l = load_layer(W, li); DevLayer& d = L[li]; d.mm = l.mm;
    d.nm_mhc = (int)(l.mhc_norm.size() / WIDTH); d.nm_ap = (int)(l.attn_pre.size() / HID); d.nm_mp = (int)(l.mlp_pre.size() / HID); d.nm_qk = (int)(l.q_norm.size() / HDIM); d.nm_g = (int)l.lin_g.size();
    for (int b = 0; b < 2; ++b) { for (int m = 0; m < d.nm_mhc; ++m) { std::vector<__bf16> o((size_t)48 * 2 * 4 * 24 * 64);   // mhc_step weights [48][2 parts][4 streams][24][64], RMSNorm gain folded in
        for (int cb = 0; cb < 48; ++cb) for (int s = 0; s < 4; ++s) for (int n = 0; n < 24; ++n) for (int k = 0; k < 64; ++k) { const size_t kg = (size_t)s * HID + cb * 64 + k; const float w = (l.mhc_norm[(size_t)m * WIDTH + kg] + 1.0f) * l.phi[b][kg * 24 + n]; const __bf16 hi = (__bf16)w, mid = (__bf16)(w - (float)hi);
          o[((((size_t)cb * 2 + 0) * 4 + s) * 24 + n) * 64 + k] = hi; o[((((size_t)cb * 2 + 1) * 4 + s) * 24 + n) * 64 + k] = mid; }
        d.phi[b][m] = res(o); }
      VF par(27); par[0] = l.a_pre[b]; par[1] = l.a_post[b]; par[2] = l.a_res[b]; for (int s = 0; s < 4; ++s) { par[3 + s] = l.b_pre[b][s]; par[7 + s] = l.b_post[b][s]; } for (int i = 0; i < 16; ++i) par[11 + i] = l.b_res[b][i]; d.par[b] = res(par); }
    d.gattn = res(plus1(l.attn_pre)); d.gmlp = res(plus1(l.mlp_pre)); d.qn = res(plus1(l.q_norm)); d.kn = res(plus1(l.k_norm)); d.sink = res(l.sinks);
    for (int m = 0; m < d.nm_g; ++m) d.wg[m] = res(tile_small(l.lin_g[m], 24, HID, 1));
    d.qkv = make_lin(l.qkv); d.proj = make_lin(l.proj);
    if (l.mm) { d.upg = make_lin(l.up_gate); d.dwn = make_lin(l.down); return; }
    d.split = make_lin({l.split}); d.merge = make_lin({l.merge}); d.sh1 = make_lin({l.sh_fc1}); d.sh2 = make_lin({l.sh_fc2}); d.ms1 = make_lin(l.ms_fc1); d.ms2 = make_lin(l.ms_fc2);
    d.hG = l.gate_bank.q; d.hU = l.up_bank.q; d.hD = l.down_bank.q; d.sg = res(l.gate_bank.s, NEXP * DEXP); d.su = res(l.up_bank.s, NEXP * DEXP); d.sd = res(l.down_bank.s, NEXP * 256); d.rb = res(l.router_b);
    std::vector<__bf16> Wrt((size_t)MOE_HEADS * RSZ); for (int h = 0; h < MOE_HEADS; ++h) for (int n = 0; n < 256; ++n) for (int k = 0; k < 256; ++k) { const float w = l.router_w[((size_t)h * 256 + n) * 256 + k]; const __bf16 hi = (__bf16)w, mid = (__bf16)(w - (float)hi), lo = (__bf16)(w - (float)hi - (float)mid); const __bf16 part[3] = {hi, mid, lo};
      for (int q = 0; q < 3; ++q) Wrt[(size_t)h * RSZ + (((size_t)q * 4 + k / 64) * 256 + n) * 64 + k % 64] = part[q]; }
    d.wr = res(Wrt); }
  void build() { L.resize(40); for (int li = 0; li < 40; ++li) build_layer(li); A = load_adapters(W); { int k = 0; for (int li = 0; li < 40; ++li) moe_idx[li] = L[li].mm ? -1 : k++; }
    auto tr = [&](const VF& w, int K) { VF o((size_t)K * WIDTH); for (int n = 0; n < WIDTH; ++n) for (int k = 0; k < K; ++k) o[(size_t)k * WIDTH + n] = w[(size_t)n * K + k]; return o; };
    auto fold = [&](const VF& gain, const VF& w, int N) { VF o((size_t)N * WIDTH); for (int c = 0; c < N; ++c) for (int k = 0; k < WIDTH; ++k) o[(size_t)c * WIDTH + k] = (gain[k] + 1.0f) * w[(size_t)c * WIDTH + k]; return o; };
    d_wtv = res(tr(A.vw, 48)); d_wta = res(tr(A.aw, 64)); d_wtt = res(tr(A.tw, 5120)); d_vb = res(A.vb); d_ab = res(A.ab); d_tb = res(A.tb);
    d_wlv = res(tile_small(fold(A.nv, A.lv, 48), 48, WIDTH, 3)); d_wla = res(tile_small(fold(A.na, A.la, 64), 64, WIDTH, 3)); d_te = dalloc<float>(64); VF te0(64, 0.0f); for (int i = 0; i < 32; ++i) te0[i] = 1.0f; d_te0 = res(te0);
    d_rawG = dalloc<int8_t>(nexp() * DEXP * 256); d_rawU = dalloc<int8_t>(nexp() * DEXP * 256); d_rawD = dalloc<int8_t>(nexp() * 256 * DEXP); for (int i = 0; i < 2; ++i) { d_wgu2[i] = dalloc<int8_t>(nexp() * GUS); d_wd2[i] = dalloc<int8_t>(nexp() * DNS); } CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking)); }   // non-blocking: a plain stream synchronises with the default stream, which serialises the upload with every kernel
  ~Engine() { if (loader.joinable()) loader.join(); }

  // ------------------------------------------------------------------ layout
  // all layouts up front: work buffers are sized for the largest, use(i) switches
  void set_layouts(const std::vector<Layout>& ls) { if (d_x) { fprintf(stderr, "set_layouts: call once\n"); exit(1); } long mx[3] = {0, 0, 0};
    for (auto& lay : ls) { const Rope R = make_rope(lay, A.bands); const Groups g = lay.groups(); LayDev d; d.T = lay.tokens(); d.Nc = lay.clip(); for (int m = 0; m < 3; ++m) { d.GN[m] = g.n[m]; mx[m] = std::max(mx[m], g.n[m]); } d.Spad = (int)((d.T + 127) / 128 * 128);
      d.nt_max = (int)((d.T * TOPK + moe8f::BMR - 1) / moe8f::BMR) + EXPERTS; d.Rp = (long)d.nt_max * moe8f::BMR; d.d_rc = dup(R.cs); d.d_rs = dup(R.sn); lays.push_back(d); T = std::max(T, d.T); Spad = std::max(Spad, d.Spad); nt_max = std::max(nt_max, d.nt_max); Rp = std::max(Rp, d.Rp); }
    GN[0] = mx[0]; GN[1] = mx[1]; GN[2] = mx[2];
    d_x = dalloc<__bf16>(T * WIDTH); d_xn = dalloc<__bf16>(T * HID); d_qkv = dalloc<__bf16>(T * 3 * HID); d_att = dalloc<__bf16>(T * HID); d_bout = dalloc<__bf16>(T * HID); d_min = dalloc<__bf16>(T * HID); d_mout = dalloc<__bf16>(T * HID);
    d_a1 = dalloc<__bf16>(T * 1280); d_act = dalloc<__bf16>(T * 8192); d_y = dalloc<__bf16>((size_t)Rp * 256);
    d_r = dalloc<float>(T); d_coef = dalloc<float>(T * 24); d_g = dalloc<float>(T * 24); d_sq = dalloc<float>((size_t)24 * T); d_ksc = dalloc<float>((size_t)24 * (Spad / 16)); d_lse = dalloc<float>((size_t)24 * T);
    d_score = dalloc<float>(T * 256); d_prob = dalloc<float>((size_t)MOE_HEADS * T * TOPK); d_probp = dalloc<float>(Rp); d_sx = dalloc<float>(T); d_xg = dalloc<float>(T * 12); d_xg2 = dalloc<float>(T * 32);
    d_vin = dalloc<float>(GN[0] * 48); d_ain = dalloc<float>(GN[1] * 64); d_txt = dalloc<float>(GN[2] * 5120); d_ov = dalloc<float>(GN[0] * 48); d_oa = dalloc<float>(GN[1] * 64);
    d_Xq = dalloc<int8_t>((size_t)(T + 3 * BMG) * HID); d_q2 = dalloc<int8_t>((size_t)(T + 3 * BMG) * 8192); d_q8 = dalloc<int8_t>((size_t)24 * T * 128); d_k8 = dalloc<int8_t>((size_t)24 * Spad * 128); d_vt8 = dalloc<int8_t>((size_t)24 * 128 * Spad); d_xq = dalloc<int8_t>(T * 256);
    d_vm = dalloc<unsigned>(24 * 128); d_cnt = dalloc<unsigned>(EXPERTS); d_fill = dalloc<unsigned>(EXPERTS);
    d_sel = dalloc<int>((size_t)MOE_HEADS * T * TOPK); d_ebase = dalloc<int>(EXPERTS); d_tile = dalloc<int>(nt_max); d_nt = dalloc<int>(1); d_gather = dalloc<int>(Rp); d_inv = dalloc<int>(T * TOPK);
    CHECK(hipMemset(d_Xq, 0, (size_t)(T + 3 * BMG) * HID)); CHECK(hipMemset(d_q2, 0, (size_t)(T + 3 * BMG) * 8192)); use(0); }
  void set_layout(const Layout& lay) { set_layouts({lay}); }
  void use(int i) { const LayDev& d = lays[i]; T = d.T; NC = d.Nc; for (int m = 0; m < 3; ++m) GN[m] = d.GN[m]; Spad = d.Spad; nt_max = d.nt_max; Rp = d.Rp; d_rc = d.d_rc; d_rs = d.d_rs; }
  std::vector<std::array<long, 3>> ranges(int nmod) const { std::vector<std::array<long, 3>> r; if (nmod == 1) r.push_back({0, 0, T}); else { long off = 0; for (int m = 0; m < 3; ++m) { if (GN[m]) r.push_back({(long)m, off, GN[m]}); off += GN[m]; } } return r; }
  std::vector<std::array<long, 3>> mods() const { return ranges(3); }
  long tbase(long m) const { long o = 0; for (int i = 0; i < m; ++i) o += (GN[i] + BMG - 1) / BMG * BMG; return o; }   // each modality's codes start on a tile boundary

  // ------------------------------------------------------------------ building blocks (all with per-(row, 256-group) activation scales)
  void gemm(const Lin& Ln, const int8_t* q, const float* xsg, __bf16* c, long ldc, bool acc, bool sg) { const int G = Ln.K / 256;
    for (auto [m, off, n] : mods()) { const int wi = Ln.nmod == 1 ? 0 : (int)m; g8::GemmArgs a{q + tbase(m) * Ln.K, Ln.w[wi], xsg + off * G, Ln.ws[wi], c + off * ldc, (int)n, Ln.N, Ln.K, ldc};
      if (sg) { if (acc) g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 1, 1, 1>(a); else g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 1>(a); } else { if (acc) g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 1, 1, 0>(a); else g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 0>(a); } } }
  void quant(const __bf16* x, long ldx, int K, const float* gate) { const int G = K / 256; const unsigned nth = K == 3072 ? 32 : ((K / 256 + 7) / 8) * 32;
    for (auto [m, off, n] : mods()) { const float* gp = gate ? gate + off * 24 : nullptr; int8_t* qo = d_q2 + tbase(m) * K; float* so = d_xg2 + off * G; const __bf16* xi = x + off * ldx;
      if (K == 3072) g8::rotq8<12, 1><<<(unsigned)n, 32>>>(xi, qo, so, K, ldx, BMG, gp); else g8::rotq8<8, 1><<<(unsigned)n, nth>>>(xi, qo, so, K, ldx, BMG, gp); } }
  void binq(const float* gain, int nmod, __bf16* xn) { for (auto [m, off, n] : mods()) lk::bin_rotq8<1><<<(unsigned)((n + 7) / 8), 256>>>(d_x + off * WIDTH, d_coef + off * 24, gain + (nmod == 1 ? 0 : m) * HID, d_Xq + tbase(m) * HID, d_xg + off * 12, xn ? xn + off * HID : nullptr, (int)n, EPS, BMG); }
  // connect with bout (nullptr: none) + rms + logits + coefficients of branch b of layer nl
  void step(const __bf16* bout, const DevLayer& nl, int b) { for (auto [m, off, n] : ranges(nl.nm_mhc)) lk::mhc_step<2><<<(unsigned)((n + lk::MS_BM - 1) / lk::MS_BM), lk::MS_NTH>>>(d_x + off * WIDTH, bout ? bout + off * HID : nullptr, d_coef + off * 24, nl.phi[b][m], nl.par[b], d_r + off, (int)n, EPS); }
  void gates(const DevLayer& d) { for (auto [m, off, n] : ranges(d.nm_g)) lk::smalln_gemm<<<(unsigned)((n + lk::SN_BMR - 1) / lk::SN_BMR), lk::SN_NTH>>>(d_xn + off * HID, HID, d.wg[m], 1, nullptr, d_g + off * 24, 24, (int)n, 24, HID); }
  void attn(const DevLayer& d) { const __bf16* V = d_qkv + 2 * HID; const float scale = 1.0f / std::sqrt(128.0f);
    lk::qk_prep_i8<<<dim3(Spad / 16, 24, 1), 512>>>(d_qkv, d_qkv + HID, 3 * HID, d.qn, d.kn, d_rc, d_rs, d_q8, d_sq, d_k8, d_ksc, (int)T, Spad, d.nm_qk, (int)GN[0], (int)GN[1], EPS);
    CHECK(hipMemsetAsync(d_vm, 0, 24 * 128 * 4, 0)); aq8::vmax_kernel<<<dim3(64, 24, 1), 128>>>(V, d_vm, (int)T, 24, 3 * HID, 0); aq8::quant_vt_i8_tiled<<<dim3(Spad / 64, 24, 1), 256>>>(V, d_vm, d_vt8, (int)T, Spad, 24, 3 * HID, 0, 128);
    aq8::Args6 a{d_q8, d_k8, d_sq, d_ksc, d_vt8, d_vm, d.sink, d_att, d_lse, (int)T, Spad, 24, 0, HID, scale, 1e30f, nullptr}; aq8::launch_attention(a, (int)GN[0]); }
  // raw expert banks of layer li: host (mmapped checkpoint) -> device -> kernel layout in the layer's slot
  bool pinned(int li) const { return moe_idx[li] >= 0 && moe_idx[li] < (int)pin_gu.size(); }
  bool loaded(int li) const { return pinned(li) ? pin_ok[moe_idx[li]] != 0 : slot_layer[li & 1] == li; }
  void mark(int li) { if (pinned(li)) pin_ok[moe_idx[li]] = 1; else slot_layer[li & 1] = li; }
  int8_t* sgu(int li) { return pinned(li) ? pin_gu[moe_idx[li]] : d_wgu2[li & 1]; }
  int8_t* sdn(int li) { return pinned(li) ? pin_dn[moe_idx[li]] : d_wd2[li & 1]; }
  void add_cache(int n) { for (int i = 0; i < n; ++i) { pin_gu.push_back(dalloc<int8_t>(nexp() * GUS)); pin_dn.push_back(dalloc<int8_t>(nexp() * DNS)); pin_ok.push_back(0); } }
  // as many layers as fit in the device memory that is free now, minus a reserve; call after the work buffers exist
  int auto_cache(size_t reserve_bytes) { size_t fr = 0, tt = 0; CHECK(hipMemGetInfo(&fr, &tt)); const size_t per = nexp() * (GUS + DNS); int n = fr > reserve_bytes ? (int)((fr - reserve_bytes) / per) : 0; n = std::min(n, 36 - (int)pin_gu.size()); add_cache(n); return (int)pin_gu.size(); }
  // page-locked host copies for every MoE layer that is not cached on the device (uploads from pageable memory stall the card's
  // compute: measured 0.5 s per forward for 11 layers). Costs host RAM: 755 MB per layer for a TP4 rank.
  void pin_streamed() { const size_t nb = nexp() * DEXP * 256, e0 = (size_t)mh0 * EXPERTS * DEXP * 256; std::vector<int> todo; for (int li = 0; li < 40; ++li) if (!L[li].mm && !pinned(li) && !hpin[li]) { void* h = nullptr; CHECK(hipHostMalloc(&h, 3 * nb, 0)); hpin[li] = (int8_t*)h; todo.push_back(li); }
    par_for((long)todo.size() * 3, [&](long j) { const int li = todo[j / 3]; const DevLayer& d = L[li]; const int8_t* src = (j % 3 == 0 ? d.hG : j % 3 == 1 ? d.hU : d.hD) + e0; memcpy(hpin[li] + (j % 3) * nb, src, nb); }); }
  void load_blocking(int li, hipStream_t sm) { const DevLayer& d = L[li]; const size_t ne = nexp(), nb = ne * DEXP * 256, e0 = (size_t)mh0 * EXPERTS * DEXP * 256; const int8_t* h = hpin[li];
    CHECK(hipMemcpyWithStream(d_rawG, h ? h : d.hG + e0, nb, hipMemcpyHostToDevice, sm)); CHECK(hipMemcpyWithStream(d_rawU, h ? h + nb : d.hU + e0, nb, hipMemcpyHostToDevice, sm)); CHECK(hipMemcpyWithStream(d_rawD, h ? h + 2 * nb : d.hD + e0, nb, hipMemcpyHostToDevice, sm));
    rp::repack_gu<<<(unsigned)(ne * 40960 / 256), 256, 0, sm>>>(d_rawG, d_rawU, sgu(li), (int)ne); rp::repack_dn<<<(unsigned)(ne * 20480 / 256), 256, 0, sm>>>(d_rawD, sdn(li), (int)ne); CHECK(hipStreamSynchronize(sm)); }
  int next_moe(int li) const { for (int j = li + 1; j < 40; ++j) if (!L[j].mm) return j; return -1; }
  void join_loader() { if (loading >= 0) { const double t0 = now_ms(); loader.join(); t_load_wait += now_ms() - t0; mark(loading); loading = -1; } }
  // start loading layer li on the second stream from a helper thread (one load at a time: the raw staging buffers are shared)
  void prefetch(int li) { if (!async_load || li < 0 || L[li].mm || loaded(li) || loading == li) return; join_loader(); loading = li; if (!pinned(li)) slot_layer[li & 1] = -1; load_done = false; loader = std::thread([this, li] { CHECK(hipSetDevice(dev)); load_blocking(li, s2); load_done = true; }); }
  void reap() { if (loading >= 0 && load_done) { loader.join(); mark(loading); loading = -1; } }   // a finished background load, without waiting
  void load_experts(int li) { join_loader(); if (!loaded(li)) { st("expert upload + repack (blocking)", [&] { load_blocking(li, nullptr); }); mark(li); } d_wgu = sgu(li); d_wd = sdn(li); }
  // Shared use (TP4 runs the two guidance sequences interleaved on one card, both need the same layers' experts at about the same
  // time): acquire() returns the layer's slot, loading it if needed, and holds it until release(). A layer loaded in the current
  // round leaves its slot only after every sequence of the round has released it on this card (begin_round(n) says how many
  // there are). Without that rule the sequence that is ahead can evict a layer the other one still needs here, while it waits
  // on another card for a layer the other one holds there: a deadlock across cards (seen once the host was busy; C065).
  // With the rule the sequence that is behind always finds its layer, so it always advances, and the one ahead is at most two
  // MoE layers in front. Loads start as before, from prefetch_shared() at the start of the layer (while attention runs).
  std::mutex xm; std::condition_variable xcv; int users[2] = {0, 0}, rel[2] = {0, 0}, nshare = 1; bool fresh[2] = {false, false}; hipStream_t s3 = nullptr;
  void begin_round(int n) { std::unique_lock<std::mutex> l(xm); nshare = n; fresh[0] = fresh[1] = false; }
  bool can_evict(int s) const { return users[s] == 0 && (!fresh[s] || rel[s] >= nshare); }
  bool slot_free_for(int li) const { return pinned(li) || slot_layer[li & 1] == li || loading == li || can_evict(li & 1); }
  void claim(int li) { fresh[li & 1] = true; rel[li & 1] = 0; }   // the slot now belongs to layer li of this round
  void prefetch_shared(int li) { std::unique_lock<std::mutex> l(xm); reap(); if (li < 0 || L[li].mm || pinned(li) || loaded(li) || loading == li || !can_evict(li & 1)) return; prefetch(li); if (loading == li) claim(li); }
  void acquire(int li, int8_t*& gu, int8_t*& dn) { std::unique_lock<std::mutex> l(xm); xcv.wait(l, [&] { return slot_free_for(li); });
    reap(); if (loading == li || (!loaded(li) && loading >= 0)) join_loader();   // wait for a load only if it is ours, or if we must load ourselves (one load at a time)
    if (!loaded(li)) { if (!s3) CHECK(hipStreamCreateWithFlags(&s3, hipStreamNonBlocking)); if (!pinned(li)) slot_layer[li & 1] = -1; load_blocking(li, s3); mark(li); if (!pinned(li)) claim(li); }
    if (!pinned(li)) { if (!fresh[li & 1]) claim(li); ++users[li & 1]; } gu = sgu(li); dn = sdn(li); }
  // No load is started here: the upload of the next layer must overlap attention (pure compute), not the host-staged
  // exchanges that follow a release; started here it cost 0.5 s per step (results/gpu_tp4_bench_896x512_slotfix.txt).
  void release(int li) { std::unique_lock<std::mutex> l(xm); reap(); if (!pinned(li)) { --users[li & 1]; ++rel[li & 1]; } xcv.notify_all(); }
  void moe(const DevLayer& d) { const int B6 = moe8f::BMR;
    for (int h = 0; h < MOE_HEADS; ++h) { int* sel_h = d_sel + (size_t)h * T * TOPK; float* prob_h = d_prob + (size_t)h * T * TOPK; const __bf16* xh = d_min + h * 256;
      rt::router_scores<<<(unsigned)((T + rt::BMR - 1) / rt::BMR), rt::NTH>>>(xh, HID, d.wr + (size_t)h * RSZ, d_score, (int)T);
      CHECK(hipMemsetAsync(d_cnt, 0, EXPERTS * 4, 0)); rt::topk<TOPK><<<(unsigned)((T + 7) / 8), 256>>>(d_score, d.rb + h * EXPERTS, sel_h, prob_h, d_cnt, (int)T, ROUTE_SCALE);
      CHECK(hipMemsetAsync(d_tile, 0xFF, (size_t)nt_max * 4, 0)); CHECK(hipMemsetAsync(d_gather, 0xFF, (size_t)Rp * 4, 0)); CHECK(hipMemsetAsync(d_probp, 0, (size_t)Rp * 4, 0));
      rt::route_prefix<<<1, EXPERTS>>>(d_cnt, d_ebase, d_fill, d_tile, d_nt, B6); rt::route_place<TOPK><<<(unsigned)((T * TOPK + 255) / 256), 256>>>(sel_h, prob_h, d_ebase, d_fill, d_gather, d_probp, d_inv, (int)T);
      g8::rotq8<1><<<(unsigned)T, 32>>>(xh, d_xq, d_sx, 256, HID, 0);
      moe8f::FArgs fa{d_xq, d_gather, d_wgu + (size_t)h * EXPERTS * GUS, d_wd + (size_t)h * EXPERTS * DNS, d_sx, d.sg + (size_t)h * EXPERTS * DEXP, d.su + (size_t)h * EXPERTS * DEXP, d.sd + (size_t)h * EXPERTS * 256, d_probp, d_tile, d_y, 0};
      moe8f::moe_fused<<<nt_max, moe8f::NTH>>>(fa); moe8::moe_scatter<<<(unsigned)((T + 7) / 8), 256>>>(d_y, d_inv, d_mout + h * 256, (int)T, TOPK, HID); } }

  // ------------------------------------------------------------------ one layer. On entry d_coef holds this layer's attention coefficients.
  void branches(int li) { const DevLayer& d = L[li];
    st("branch input + quantise", [&] { binq(d.gattn, d.nm_ap, d_xn); });
    st("gates + QKV", [&] { gates(d); gemm(d.qkv, d_Xq, d_xg, d_qkv, 3 * HID, false, false); });
    st("attention (q/k/v prep + INT8 core)", [&] { attn(d); });
    st("gate + output projection", [&] { quant(d_att, HID, HID, d_g); gemm(d.proj, d_q2, d_xg2, d_bout, HID, false, false); });
    st("mHC step (connect + logits + coef)", [&] { step(d_bout, d, 1); });
    st("branch input + quantise", [&] { binq(d.gmlp, d.nm_mp, nullptr); });
    if (d.mm) { st("dense MLP (up/gate + SwiGLU, down)", [&] { gemm(d.upg, d_Xq, d_xg, d_act, 8192, false, true); quant(d_act, 8192, 8192, nullptr); gemm(d.dwn, d_q2, d_xg2, d_bout, HID, false, false); }); return; }
    load_experts(li); prefetch(next_moe(li));
    st("split", [&] { gemm(d.split, d_Xq, d_xg, d_min, HID, false, false); });
    st("routing + experts (12 heads)", [&] { moe(d); });
    st("merge + shared + modality experts", [&] { quant(d_mout, HID, HID, nullptr); gemm(d.merge, d_q2, d_xg2, d_bout, HID, false, false);
      gemm(d.sh1, d_Xq, d_xg, d_a1, 1280, false, true); quant(d_a1, 1280, 1280, nullptr); gemm(d.sh2, d_q2, d_xg2, d_bout, HID, true, false);
      gemm(d.ms1, d_Xq, d_xg, d_a1, 1280, false, true); quant(d_a1, 1280, 1280, nullptr); gemm(d.ms2, d_q2, d_xg2, d_bout, HID, true, false); }); }
  void connect_last() { st("mHC step (connect + logits + coef)", [&] { lk::mhc_connect<<<(unsigned)((T + 7) / 8), 256>>>(d_x, d_bout, d_coef, (int)T); }); }
  // layer li on whatever is in d_x, on its own (validation): coefficients from scratch, plain connect at the end
  void layer_isolated(int li) { step(nullptr, L[li], 0); branches(li); connect_last(); }

  // ------------------------------------------------------------------ forward. video [48][Nv], audio [64][La] (channel-major, as the sampler holds them), text [Lt][5120]
  // Reference images: `video` holds the clip only ([48][Nc]); the reference rows (video modality, timestep 0) come from set_refs,
  // and `text` carries the prompt tokens followed by one special token per reference.
  VF ref_rows; void set_refs(const VF& rows) { ref_rows = rows; }
  void pre(const float* video, const float* audio, const float* text, float timestep) { const long Nv = GN[0], La = GN[1], Lt = GN[2], Nr = Nv - NC; VF vin(Nv * 48), ain(La * 64), te(64);
    if ((long)ref_rows.size() != Nr * 48) { fprintf(stderr, "layout has %ld reference rows, set_refs gave %zu\n", Nr, ref_rows.size() / 48); exit(1); }
    for (long t = 0; t < NC; ++t) for (int c = 0; c < 48; ++c) vin[t * 48 + c] = video[c * NC + t]; std::copy(ref_rows.begin(), ref_rows.end(), vin.begin() + NC * 48);
    for (long t = 0; t < La; ++t) for (int c = 0; c < 64; ++c) ain[t * 64 + c] = audio[c * La + t];
    const float tt = (float)(std::trunc((double)timestep) / 1000.0), pos = tt * 1000.0f; for (int i = 0; i < 32; ++i) { const float fq = std::exp(-std::log(10000.0f) * (float)i / 32), arg = pos * fq; te[i] = std::cos(arg); te[32 + i] = std::sin(arg); }
    upl(d_vin, vin); upl(d_ain, ain); CHECK(hipMemcpy(d_txt, text, (size_t)Lt * 5120 * 4, hipMemcpyHostToDevice)); upl(d_te, te);
    st("pre-adapter", [&] { lk::pre_adapter<<<(unsigned)((NC * (WIDTH / 8) + 255) / 256), 256>>>(d_vin, d_wtv, d_vb, d_te, d_x, (int)NC, 48);
      if (Nr) lk::pre_adapter<<<(unsigned)((Nr * (WIDTH / 8) + 255) / 256), 256>>>(d_vin + NC * 48, d_wtv, d_vb, d_te0, d_x + NC * WIDTH, (int)Nr, 48);
      lk::pre_adapter<<<(unsigned)((La * (WIDTH / 8) + 255) / 256), 256>>>(d_ain, d_wta, d_ab, d_te, d_x + Nv * WIDTH, (int)La, 64);
      lk::pre_adapter<<<(unsigned)((Lt * (WIDTH / 8) + 255) / 256), 256>>>(d_txt, d_wtt, d_tb, d_te0, d_x + (Nv + La) * WIDTH, (int)Lt, 5120); }); }
  void post(VF& vout, VF& aout) { const long Nv = GN[0], La = GN[1];
    st("post-adapter", [&] { lk::row_rms<<<(unsigned)((T + 7) / 8), 256>>>(d_x, WIDTH, d_r, (int)T, WIDTH, EPS);
      lk::smalln_gemm<<<(unsigned)((Nv + 127) / 128), lk::SN_NTH>>>(d_x, WIDTH, d_wlv, 3, d_r, d_ov, 48, (int)Nv, 48, WIDTH); lk::smalln_gemm<<<(unsigned)((La + 127) / 128), lk::SN_NTH>>>(d_x + Nv * WIDTH, WIDTH, d_wla, 3, d_r + Nv, d_oa, 64, (int)La, 64, WIDTH); });
    const VF gv = down(d_ov, NC * 48), ga = down(d_oa, La * 64); vout.resize(48 * NC); aout.resize(64 * La);
    for (long t = 0; t < NC; ++t) for (int c = 0; c < 48; ++c) vout[c * NC + t] = gv[t * 48 + c]; for (long t = 0; t < La; ++t) for (int c = 0; c < 64; ++c) aout[c * La + t] = ga[t * 64 + c]; }
  template <class F> void forward(const float* video, const float* audio, const float* text, float timestep, VF& vout, VF& aout, F after_layer) {
    prefetch(next_moe(-1)); pre(video, audio, text, timestep); after_layer(-1);
    st("mHC step (connect + logits + coef)", [&] { step(nullptr, L[0], 0); });
    for (int li = 0; li < 40; ++li) { branches(li); if (li < 39) st("mHC step (connect + logits + coef)", [&] { step(d_bout, L[li + 1], 0); }); else connect_last(); after_layer(li); }
    post(vout, aout); }
  void forward(const float* video, const float* audio, const float* text, float timestep, VF& vout, VF& aout) { forward(video, audio, text, timestep, vout, aout, [](int) {}); }
};
}  // namespace m2
