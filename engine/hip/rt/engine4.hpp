// MAGI-2 on four GPUs (TP4): one forward split across all cards, and the two guidance forwards of a step run interleaved.
// Results are bit-identical to the single-GPU engine (engine1.hpp).
//
// Each card r holds one resident Engine (weights, expert loader) and one context per sequence (cond, uncond). A context owns
//   - a quarter of the token ROWS of its sequence: the stream state of those rows lives only there, and every row-wise stage runs
//     there (hyper-connections, branch input + quantiser, gates, output projection, split, merge, shared experts, dense MLPs, adapters);
//   - a quarter of the HEADS: 6 attention heads (QKV slice + INT8 attention over all tokens) and 3 MoE heads (routing + fused
//     experts over all tokens; only their expert banks are streamed to the card).
// Four exchanges per MoE layer (two per dense layer), all "download own part, wait for the other ranks, upload their parts":
//   X1 all-gather of the INT8 branch-input codes (every rank needs all rows to project its heads)
//   X2 attention output rows -> their row owners        X3 expert input columns -> their head owners
//   X4 expert output rows -> their row owners
// Transport is through host memory: direct cross-device copies run at 5 GB/s into a rank in this pattern, host staging at 12.8,
// and nothing raises that (pinned memory, parallel streams: rt/gather_test.hip). So the exchanges are hidden instead: each context
// copies on its own non-blocking stream, and while one sequence exchanges, the other sequence's kernels keep the card busy.
#pragma once
#include "engine1.hpp"
#include <functional>
namespace m2 {
constexpr int NR = 4, NA = HEADS / NR /*6 attention heads per rank*/, WA = NA * HDIM /*768*/, NM = MOE_HEADS / NR /*3 MoE heads*/, WM = NM * MOE_HDIM /*768*/;
struct Barrier { std::mutex m; std::condition_variable cv; int n, waiting = 0; long gen = 0; explicit Barrier(int k) : n(k) {}
  void wait() { std::unique_lock<std::mutex> l(m); const long g = gen; if (++waiting == n) { waiting = 0; ++gen; cv.notify_all(); } else cv.wait(l, [&] { return gen != g; }); } };
struct Sub { int m; long loff, n, tb; };   // one modality inside a rank's rows: modality, first local row, rows, first row of its tiles in the rank's tiled buffers
struct RankLay { long r0 = 0, n = 0, trows = 0; std::vector<Sub> subs; };
struct Lay4 { long T = 0, GN[3] = {0, 0, 0}, Rp = 0, Nc = 0; int Spad = 0, nt_max = 0; RankLay rk[NR]; std::vector<float> rc, rs; };
inline Lay4 make_lay4(const Layout& lay, const std::vector<float>& bands) { Lay4 L; const Rope R = make_rope(lay, bands); const Groups g = lay.groups(); L.T = lay.tokens(); L.Nc = lay.clip(); for (int m = 0; m < 3; ++m) L.GN[m] = g.n[m]; L.Spad = (int)((L.T + 127) / 128 * 128);
  L.nt_max = (int)((L.T * TOPK + moe8f::BMR - 1) / moe8f::BMR) + EXPERTS; L.Rp = (long)L.nt_max * moe8f::BMR; L.rc = R.cs; L.rs = R.sn;
  for (int r = 0; r < NR; ++r) { RankLay& k = L.rk[r]; k.r0 = r * L.T / NR; const long r1 = (r + 1) * L.T / NR; k.n = r1 - k.r0; long mo = 0, tb = 0;
    for (int m = 0; m < 3; ++m) { const long lo = std::max(k.r0, mo), hi = std::min(r1, mo + L.GN[m]); if (hi > lo) { k.subs.push_back({m, lo - k.r0, hi - lo, tb}); tb += (hi - lo + BMG - 1) / BMG * BMG; } mo += L.GN[m]; } k.trows = tb; }
  return L; }

struct Ctx4;
// one sequence across the four cards: layout, barrier, host staging
struct Shared4 { Barrier bar{NR}; Lay4 lay; VF ref_rows; /* reference-image rows [Nv - Nc][48] */ Ctx4* cx[NR] = {}; char *hXq[NR] = {}, *hA[NR] = {}, *hO[NR] = {}, *hM[NR][NR] = {}; float* hXg[NR] = {};
  std::function<void(int layer, int rank)> hook;   // validation: called by every rank after the pre-adapter (-1) and after each layer, own work finished
  static char* halloc(size_t n) { return (char*)aligned_alloc(4096, (n + 4095) / 4096 * 4096); }
  ~Shared4() { for (int r = 0; r < NR; ++r) { free(hXq[r]); free(hXg[r]); free(hA[r]); free(hO[r]); for (int p = 0; p < NR; ++p) free(hM[r][p]); } }
  void alloc_host() { long nl = 0, tr = 0; for (int r = 0; r < NR; ++r) { nl = std::max(nl, lay.rk[r].n); tr = std::max(tr, lay.rk[r].trows); }
    for (int r = 0; r < NR; ++r) { hXq[r] = halloc((size_t)tr * HID); hXg[r] = (float*)halloc((size_t)nl * 12 * 4); hA[r] = halloc((size_t)lay.T * WA * 2); hO[r] = halloc((size_t)lay.T * WM * 2); for (int p = 0; p < NR; ++p) hM[r][p] = halloc((size_t)nl * WM * 2); } } };

// one sequence on one card
struct Ctx4 {
  Engine* R; Shared4* S; int me; const Lay4* lay; const RankLay* my; hipStream_t xs = nullptr; hipEvent_t ev = nullptr; int8_t *wgu = nullptr, *wd = nullptr;
  bool timing = false; std::map<std::string, double> tm; std::vector<std::string> tm_order; std::vector<void*> allocs;
  ~Ctx4() { CHECK(hipSetDevice(R->dev)); CHECK(hipDeviceSynchronize()); for (void* p : allocs) CHECK(hipFree(p)); CHECK(hipStreamDestroy(xs)); CHECK(hipEventDestroy(ev)); }   // frees this sequence's buffers on its card
  // local rows
  __bf16 *x, *xn, *bout, *a1, *act, *att_src[NR], *min_dst[NR], *mo_src[NR]; float *coef, *rr, *gt, *xg_src[NR], *xg2, *vin, *ain, *txt, *ov, *oa, *te, *rc, *rs; int8_t *Xq_src[NR], *q2;
  // all tokens, own heads
  __bf16 *qkv, *att, *min, *mout, *yb; int8_t *q8, *k8, *vt8, *xq; float *sq, *ksc, *lse, *score, *prob, *probp, *sx; unsigned *vm, *cnt, *fill; int *sel, *ebase, *tile, *ntl, *gather, *inv;
  Ctx4(Engine* res, Shared4* sh, int rank) : R(res), S(sh), me(rank), lay(&sh->lay), my(&sh->lay.rk[rank]) {   // call with the card's device current
    const long nl = my->n, tr = my->trows, T = lay->T, Rp = lay->Rp; const int Sp = lay->Spad, ntm = lay->nt_max;
    CHECK(hipStreamCreateWithFlags(&xs, hipStreamNonBlocking)); CHECK(hipEventCreate(&ev)); g_alloc_log = &allocs;
    x = dalloc<__bf16>(nl * WIDTH); xn = dalloc<__bf16>(nl * HID); bout = dalloc<__bf16>(nl * HID); a1 = dalloc<__bf16>(nl * 1280); act = dalloc<__bf16>(nl * 8192); coef = dalloc<float>(nl * 24); rr = dalloc<float>(nl); gt = dalloc<float>(nl * 24); xg2 = dalloc<float>(nl * 32);
    q2 = dalloc<int8_t>((size_t)tr * 8192); CHECK(hipMemset(q2, 0, (size_t)tr * 8192));
    for (int s = 0; s < NR; ++s) { const RankLay& o = lay->rk[s]; Xq_src[s] = dalloc<int8_t>((size_t)o.trows * HID); CHECK(hipMemset(Xq_src[s], 0, (size_t)o.trows * HID)); xg_src[s] = dalloc<float>(o.n * 12); att_src[s] = dalloc<__bf16>(nl * WA); min_dst[s] = dalloc<__bf16>(nl * WM); mo_src[s] = dalloc<__bf16>(nl * WM); }
    vin = dalloc<float>(nl * 48); ain = dalloc<float>(std::min(nl, lay->GN[1]) * 64); txt = dalloc<float>(std::min(nl, lay->GN[2]) * 5120); ov = dalloc<float>(nl * 48); oa = dalloc<float>(std::min(nl, lay->GN[1]) * 64); te = dalloc<float>(64); rc = dup(lay->rc); rs = dup(lay->rs);
    qkv = dalloc<__bf16>(T * 3 * WA); att = dalloc<__bf16>(T * WA); min = dalloc<__bf16>(T * WM); mout = dalloc<__bf16>(T * WM); yb = dalloc<__bf16>((size_t)Rp * 256);
    q8 = dalloc<int8_t>((size_t)NA * T * 128); k8 = dalloc<int8_t>((size_t)NA * Sp * 128); vt8 = dalloc<int8_t>((size_t)NA * 128 * Sp); xq = dalloc<int8_t>(T * 256);
    sq = dalloc<float>((size_t)NA * T); ksc = dalloc<float>((size_t)NA * (Sp / 16)); lse = dalloc<float>((size_t)NA * T); score = dalloc<float>(T * 256); prob = dalloc<float>((size_t)NM * T * TOPK); probp = dalloc<float>(Rp); sx = dalloc<float>(T);
    vm = dalloc<unsigned>(NA * 128); cnt = dalloc<unsigned>(EXPERTS); fill = dalloc<unsigned>(EXPERTS); sel = dalloc<int>((size_t)NM * T * TOPK); ebase = dalloc<int>(EXPERTS); tile = dalloc<int>(ntm); ntl = dalloc<int>(1); gather = dalloc<int>(Rp); inv = dalloc<int>(T * TOPK); g_alloc_log = nullptr; }
  template <class F> void st(const char* nm, F f) { if (!timing) { f(); return; } CHECK(hipDeviceSynchronize()); const double t0 = now_ms(); f(); CHECK(hipDeviceSynchronize()); if (!tm.count(nm)) tm_order.push_back(nm); tm[nm] += now_ms() - t0; }
  static unsigned g64(long n) { return (unsigned)((n + lk::MS_BM - 1) / lk::MS_BM); }
  // everything this context has launched is finished (kernels of both sequences share the card's default stream)
  void own_done() { CHECK(hipEventRecord(ev, nullptr)); CHECK(hipEventSynchronize(ev)); }
  // copies on the context's own stream: they do not wait for, or hold up, the other sequence's kernels
  void d2h(void* dst, const void* src, size_t n) { CHECK(hipMemcpyWithStream(dst, src, n, hipMemcpyDeviceToHost, xs)); }
  void h2d(void* dst, const void* src, size_t n) { CHECK(hipMemcpyWithStream(dst, src, n, hipMemcpyHostToDevice, xs)); }

  // ------------------------------------------------------------------ row-wise stages on the rank's own rows
  void step(const __bf16* bo, const DevLayer& nl, int b) {
    if (nl.nm_mhc == 1) { lk::mhc_step<2><<<g64(my->n), lk::MS_NTH>>>(x, bo, coef, nl.phi[b][0], nl.par[b], rr, (int)my->n, EPS); return; }
    for (const Sub& s : my->subs) lk::mhc_step<2><<<g64(s.n), lk::MS_NTH>>>(x + s.loff * WIDTH, bo ? bo + s.loff * HID : nullptr, coef + s.loff * 24, nl.phi[b][s.m], nl.par[b], rr + s.loff, (int)s.n, EPS); }
  void binq(const float* gain, int nmod, __bf16* xno) { for (const Sub& s : my->subs) lk::bin_rotq8<1><<<(unsigned)((s.n + 7) / 8), 256>>>(x + s.loff * WIDTH, coef + s.loff * 24, gain + (nmod == 1 ? 0 : s.m) * HID, Xq_src[me] + s.tb * HID, xg_src[me] + s.loff * 12, xno ? xno + s.loff * HID : nullptr, (int)s.n, EPS, BMG); }
  void gates(const DevLayer& d) { auto run = [&](long off, long n, const __bf16* w) { lk::smalln_gemm<<<(unsigned)((n + lk::SN_BMR - 1) / lk::SN_BMR), lk::SN_NTH>>>(xn + off * HID, HID, w, 1, nullptr, gt + off * 24, 24, (int)n, 24, HID); };
    if (d.nm_g == 1) run(0, my->n, d.wg[0]); else for (const Sub& s : my->subs) run(s.loff, s.n, d.wg[s.m]); }
  void gemm_loc(const Lin& Ln, const int8_t* q, const float* xsg, __bf16* c, long ldc, bool acc, bool sg) { const int G = Ln.K / 256;
    for (const Sub& s : my->subs) { const int wi = Ln.nmod == 1 ? 0 : s.m; g8::GemmArgs a{q + s.tb * Ln.K, Ln.w[wi], xsg + s.loff * G, Ln.ws[wi], c + s.loff * ldc, (int)s.n, Ln.N, Ln.K, ldc};
      if (sg) { if (acc) g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 1, 1, 1>(a); else g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 1>(a); } else { if (acc) g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 1, 1, 0>(a); else g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 0>(a); } } }
  void quant_loc(const __bf16* xi, long ldx, int K) { const int G = K / 256; const unsigned nth = K == 3072 ? 32 : ((K / 256 + 7) / 8) * 32;
    for (const Sub& s : my->subs) { if (K == 3072) g8::rotq8<12, 1><<<(unsigned)s.n, 32>>>(xi + s.loff * ldx, q2 + s.tb * K, xg2 + s.loff * G, K, ldx, BMG); else g8::rotq8<8, 1><<<(unsigned)s.n, nth>>>(xi + s.loff * ldx, q2 + s.tb * K, xg2 + s.loff * G, K, ldx, BMG); } }
  // the 768 columns that head-owner p produced for this rank's rows -> their place in the full 3072-wide tiled codes (gate optional)
  void quant_slice(const __bf16* src, int p, const float* gate) { for (const Sub& s : my->subs) g8::rotq8<12, 1><<<(unsigned)s.n, 32>>>(src + s.loff * WA, q2 + s.tb * HID, xg2 + s.loff * 12, WA, WA, BMG, gate ? gate + s.loff * 24 + NA * p : nullptr, 24, HID / 64, 12 * p, 12, 3 * p); }

  // ------------------------------------------------------------------ exchanges (host staged, own stream)
  void x_codes() { own_done(); d2h(S->hXq[me], Xq_src[me], (size_t)my->trows * HID); d2h(S->hXg[me], xg_src[me], (size_t)my->n * 12 * 4); S->bar.wait();
    for (int s = 0; s < NR; ++s) if (s != me) { const RankLay& o = lay->rk[s]; h2d(Xq_src[s], S->hXq[s], (size_t)o.trows * HID); h2d(xg_src[s], S->hXg[s], (size_t)o.n * 12 * 4); } }
  // own [T][768] (this rank's heads, all rows) -> every row owner gets its rows
  void x_rows(const __bf16* own, char* const* hb, __bf16* const* dst) { const size_t rb = (size_t)WA * 2; const long r0 = my->r0, r1 = r0 + my->n; own_done();
    if (r0 > 0) d2h(hb[me], own, (size_t)r0 * rb); if (r1 < lay->T) d2h(hb[me] + (size_t)r1 * rb, own + r1 * WA, (size_t)(lay->T - r1) * rb); S->bar.wait();
    for (int p = 0; p < NR; ++p) if (p != me) h2d(dst[p], hb[p] + (size_t)r0 * rb, (size_t)my->n * rb); }
  // split outputs of this rank's rows for the other head owners -> they get all rows of their 3 MoE heads
  void x_min() { own_done(); for (int p = 0; p < NR; ++p) if (p != me) d2h(S->hM[me][p], min_dst[p], (size_t)my->n * WM * 2); S->bar.wait();
    for (int s = 0; s < NR; ++s) if (s != me) h2d(min + lay->rk[s].r0 * WM, S->hM[s][me], (size_t)lay->rk[s].n * WM * 2); }

  // ------------------------------------------------------------------ head-wise stages over all tokens
  void qkv_own(const DevLayer& d) { const Lin& Ln = d.qkv; const size_t nt = (size_t)(HID / 64) * 256 * 64;   // bytes of one 256-row N-tile
    for (int s = 0; s < NR; ++s) for (const Sub& u : lay->rk[s].subs) for (int part = 0; part < 3; ++part) { const int wi = Ln.nmod == 1 ? 0 : u.m;
      g8::GemmArgs a{Xq_src[s] + u.tb * HID, Ln.w[wi] + (size_t)(part * 12 + 3 * me) * nt, xg_src[s] + u.loff * 12, Ln.ws[wi] + part * HID + me * WA, qkv + (lay->rk[s].r0 + u.loff) * (3 * WA) + part * WA, (int)u.n, WA, HID, 3 * WA};
      g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 0>(a); } }
  void attn(const DevLayer& d) { const long T = lay->T; const int Sp = lay->Spad; const __bf16* V = qkv + 2 * WA; const float scale = 1.0f / std::sqrt(128.0f);
    lk::qk_prep_i8<<<dim3(Sp / 16, NA, 1), 512>>>(qkv, qkv + WA, 3 * WA, d.qn, d.kn, rc, rs, q8, sq, k8, ksc, (int)T, Sp, d.nm_qk, (int)lay->GN[0], (int)lay->GN[1], EPS);
    CHECK(hipMemsetAsync(vm, 0, NA * 128 * 4, 0)); aq8::vmax_kernel<<<dim3(64, NA, 1), 128>>>(V, vm, (int)T, NA, 3 * WA, 0); aq8::quant_vt_i8_tiled<<<dim3(Sp / 64, NA, 1), 256>>>(V, vm, vt8, (int)T, Sp, NA, 3 * WA, 0, 128);
    aq8::Args6 a{q8, k8, sq, ksc, vt8, vm, d.sink + NA * me, att, lse, (int)T, Sp, NA, 0, WA, scale, 1e30f, nullptr}; aq8::launch_attention(a, (int)lay->GN[0]); }
  void moe(const DevLayer& d) { const long T = lay->T; const int B6 = moe8f::BMR, ntm = lay->nt_max; const long Rp = lay->Rp;
    for (int hl = 0; hl < NM; ++hl) { const int h = NM * me + hl; int* sel_h = sel + (size_t)hl * T * TOPK; float* prob_h = prob + (size_t)hl * T * TOPK; const __bf16* xh = min + hl * 256;
      rt::router_scores<<<(unsigned)((T + rt::BMR - 1) / rt::BMR), rt::NTH>>>(xh, WM, d.wr + (size_t)h * RSZ, score, (int)T);
      CHECK(hipMemsetAsync(cnt, 0, EXPERTS * 4, 0)); rt::topk<TOPK><<<(unsigned)((T + 7) / 8), 256>>>(score, d.rb + h * EXPERTS, sel_h, prob_h, cnt, (int)T, ROUTE_SCALE);
      CHECK(hipMemsetAsync(tile, 0xFF, (size_t)ntm * 4, 0)); CHECK(hipMemsetAsync(gather, 0xFF, (size_t)Rp * 4, 0)); CHECK(hipMemsetAsync(probp, 0, (size_t)Rp * 4, 0));
      rt::route_prefix<<<1, EXPERTS>>>(cnt, ebase, fill, tile, ntl, B6); rt::route_place<TOPK><<<(unsigned)((T * TOPK + 255) / 256), 256>>>(sel_h, prob_h, ebase, fill, gather, probp, inv, (int)T);
      g8::rotq8<1><<<(unsigned)T, 32>>>(xh, xq, sx, 256, WM, 0);
      moe8f::FArgs fa{xq, gather, wgu + (size_t)hl * EXPERTS * GUS, wd + (size_t)hl * EXPERTS * DNS, sx, d.sg + (size_t)h * EXPERTS * DEXP, d.su + (size_t)h * EXPERTS * DEXP, d.sd + (size_t)h * EXPERTS * 256, probp, tile, yb, 0};
      moe8f::moe_fused<<<ntm, moe8f::NTH>>>(fa); moe8::moe_scatter<<<(unsigned)((T + 7) / 8), 256>>>(yb, inv, mout + hl * 256, (int)T, TOPK, WM); } }

  // ------------------------------------------------------------------ one layer; coef holds this layer's attention coefficients on entry
  void branches(int li) { const DevLayer& d = R->L[li]; const long r0 = my->r0; const size_t nt = (size_t)(HID / 64) * 256 * 64;
    st("branch input + quantise", [&] { binq(d.gattn, d.nm_ap, xn); gates(d); });
    st("exchange: branch-input codes", [&] { x_codes(); });
    if (!d.mm) R->prefetch_shared(li);   // this layer's experts load while attention runs
    st("QKV (own heads)", [&] { qkv_own(d); });
    st("attention (own heads)", [&] { attn(d); });
    st("exchange: attention rows", [&] { x_rows(att, S->hA, att_src); });
    st("gate + output projection", [&] { for (int p = 0; p < NR; ++p) quant_slice(p == me ? att + r0 * WA : att_src[p], p, gt); gemm_loc(d.proj, q2, xg2, bout, HID, false, false); });
    st("mHC step", [&] { step(bout, d, 1); });
    st("branch input + quantise", [&] { binq(d.gmlp, d.nm_mp, nullptr); });
    if (d.mm) { st("dense MLP", [&] { gemm_loc(d.upg, Xq_src[me], xg_src[me], act, 8192, false, true); quant_loc(act, 8192, 8192); gemm_loc(d.dwn, q2, xg2, bout, HID, false, false); }); return; }
    st("split", [&] { for (int p = 0; p < NR; ++p) { __bf16* dst = p == me ? min + r0 * WM : min_dst[p];
        for (const Sub& s : my->subs) { g8::GemmArgs a{Xq_src[me] + s.tb * HID, d.split.w[0] + (size_t)(NM * p) * nt, xg_src[me] + s.loff * 12, d.split.ws[0] + p * WM, dst + s.loff * WM, (int)s.n, WM, HID, WM}; g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 0>(a); } } });
    st("exchange: expert inputs", [&] { x_min(); });
    st("expert weights (wait)", [&] { R->acquire(li, wgu, wd); });
    st("routing + experts (own heads)", [&] { moe(d); });
    st("exchange: expert rows", [&] { x_rows(mout, S->hO, mo_src); });   // starts with own_done(): the experts have finished reading the slot
    R->release(li);
    st("merge + shared + modality experts", [&] { for (int p = 0; p < NR; ++p) quant_slice(p == me ? mout + r0 * WM : mo_src[p], p, nullptr); gemm_loc(d.merge, q2, xg2, bout, HID, false, false);
      gemm_loc(d.sh1, Xq_src[me], xg_src[me], a1, 1280, false, true); quant_loc(a1, 1280, 1280); gemm_loc(d.sh2, q2, xg2, bout, HID, true, false);
      gemm_loc(d.ms1, Xq_src[me], xg_src[me], a1, 1280, false, true); quant_loc(a1, 1280, 1280); gemm_loc(d.ms2, q2, xg2, bout, HID, true, false); }); }

  // ------------------------------------------------------------------ the rank's part of a forward (runs in its own host thread)
  // video: the clip only, [48][Nc]. Rows Nc..Nv of the video group are reference-image patches (S->ref_rows, timestep 0).
  void run(const float* video, const float* audio, const float* text, float timestep, VF* vout, VF* aout) { CHECK(hipSetDevice(R->dev)); const long Nv = lay->GN[0], La = lay->GN[1], Nc = lay->Nc; VF tev(64);
    const float tt = (float)(std::trunc((double)timestep) / 1000.0), pos = tt * 1000.0f; for (int i = 0; i < 32; ++i) { const float fq = std::exp(-std::log(10000.0f) * (float)i / 32), arg = pos * fq; tev[i] = std::cos(arg); tev[32 + i] = std::sin(arg); }
    own_done(); h2d(te, tev.data(), 64 * 4);
    for (const Sub& s : my->subs) { const long g0 = my->r0 + s.loff; const unsigned grid = (unsigned)((s.n * (WIDTH / 8) + 255) / 256);
      if (s.m == 0) { VF h(s.n * 48); const long nc = std::max(0L, std::min(s.n, Nc - g0)), nr = s.n - nc;   // clip rows, then reference rows
        for (long t = 0; t < nc; ++t) for (int c = 0; c < 48; ++c) h[t * 48 + c] = video[c * Nc + g0 + t];
        if (nr) memcpy(h.data() + nc * 48, S->ref_rows.data() + (g0 + nc - Nc) * 48, (size_t)nr * 48 * 4);
        h2d(vin, h.data(), h.size() * 4);
        if (nc) lk::pre_adapter<<<(unsigned)((nc * (WIDTH / 8) + 255) / 256), 256>>>(vin, R->d_wtv, R->d_vb, te, x + s.loff * WIDTH, (int)nc, 48);
        if (nr) lk::pre_adapter<<<(unsigned)((nr * (WIDTH / 8) + 255) / 256), 256>>>(vin + nc * 48, R->d_wtv, R->d_vb, R->d_te0, x + (s.loff + nc) * WIDTH, (int)nr, 48); }
      else if (s.m == 1) { VF h(s.n * 64); for (long t = 0; t < s.n; ++t) for (int c = 0; c < 64; ++c) h[t * 64 + c] = audio[c * La + g0 - Nv + t]; h2d(ain, h.data(), h.size() * 4); lk::pre_adapter<<<grid, 256>>>(ain, R->d_wta, R->d_ab, te, x + s.loff * WIDTH, (int)s.n, 64); }
      else { h2d(txt, text + (g0 - Nv - La) * 5120, (size_t)s.n * 5120 * 4); lk::pre_adapter<<<grid, 256>>>(txt, R->d_wtt, R->d_tb, R->d_te0, x + s.loff * WIDTH, (int)s.n, 5120); } }
    auto hook = [&](int li) { if (S->hook) { own_done(); S->hook(li, me); } };
    hook(-1); st("mHC step", [&] { step(nullptr, R->L[0], 0); });
    for (int li = 0; li < 40; ++li) { branches(li);
      st("mHC step", [&] { if (li < 39) step(bout, R->L[li + 1], 0); else lk::mhc_connect<<<(unsigned)((my->n + 7) / 8), 256>>>(x, bout, coef, (int)my->n); }); hook(li); }
    st("post-adapter", [&] { lk::row_rms<<<(unsigned)((my->n + 7) / 8), 256>>>(x, WIDTH, rr, (int)my->n, WIDTH, EPS);
      for (const Sub& s : my->subs) { if (s.m == 0) lk::smalln_gemm<<<(unsigned)((s.n + 127) / 128), lk::SN_NTH>>>(x + s.loff * WIDTH, WIDTH, R->d_wlv, 3, rr + s.loff, ov, 48, (int)s.n, 48, WIDTH); else if (s.m == 1) lk::smalln_gemm<<<(unsigned)((s.n + 127) / 128), lk::SN_NTH>>>(x + s.loff * WIDTH, WIDTH, R->d_wla, 3, rr + s.loff, oa, 64, (int)s.n, 64, WIDTH); } });
    own_done();
    for (const Sub& s : my->subs) { const long g0 = my->r0 + s.loff;
      if (s.m == 0) { const long nc = std::max(0L, std::min(s.n, Nc - g0)); if (!nc) continue; VF h(nc * 48); d2h(h.data(), ov, h.size() * 4); for (long t = 0; t < nc; ++t) for (int c = 0; c < 48; ++c) (*vout)[c * Nc + g0 + t] = h[t * 48 + c]; }
      else if (s.m == 1) { VF h(s.n * 64); d2h(h.data(), oa, h.size() * 4); for (long t = 0; t < s.n; ++t) for (int c = 0; c < 64; ++c) (*aout)[c * La + g0 - Nv + t] = h[t * 64 + c]; } } }
};

struct Engine4 { struct Seq { Shared4 S; std::vector<std::unique_ptr<Ctx4>> cx; }; std::vector<std::unique_ptr<Engine>> res; std::vector<std::unique_ptr<Seq>> seq;
  // residents are built one after the other (the checkpoint reader is not thread-safe while it maps shards)
  Engine4(mref::Checkpoint& ck, const int* devs) { for (int r = 0; r < NR; ++r) { res.emplace_back(new Engine(ck, devs[r])); res[r]->mh0 = NM * r; res[r]->mhn = NM; res[r]->build(); } }
  // one sequence per layout (cond, uncond): each gets its own contexts, barrier and host staging
  void set_layouts(const std::vector<Layout>& ls) { for (auto& l : ls) { seq.emplace_back(new Seq()); Seq& q = *seq.back(); q.S.lay = make_lay4(l, res[0]->A.bands); q.S.alloc_host();
      for (int r = 0; r < NR; ++r) { CHECK(hipSetDevice(res[r]->dev)); q.cx.emplace_back(new Ctx4(res[r].get(), &q.S, r)); q.S.cx[r] = q.cx[r].get(); } } }
  // drop every sequence (their device and host buffers); the resident weights stay. The server calls this between jobs,
  // because prompt length, references and size change the layout.
  void clear_layouts() { seq.clear(); }
  // reference-image rows of the job (token-major [rows][48]); the same for every sequence. Call before forward when the layouts have references.
  void set_refs(const VF& rows) { for (auto& q : seq) { if ((long)rows.size() != (q->S.lay.GN[0] - q->S.lay.Nc) * 48) { fprintf(stderr, "set_refs: %zu rows for a layout with %ld\n", rows.size() / 48, q->S.lay.GN[0] - q->S.lay.Nc); exit(1); } q->S.ref_rows = rows; } }
  // optional: keep as many layers' expert banks on the cards as fit (no measured gain; see C062)
  int cache_experts(size_t reserve_bytes, bool pin = true) { int n = 36; for (auto& r : res) { CHECK(hipSetDevice(r->dev)); n = std::min(n, r->auto_cache(reserve_bytes)); if (pin) r->pin_streamed(); } return n; }
  // one sequence on the four cards
  void forward(int i, const float* video, const float* audio, const float* text, float timestep, VF& vout, VF& aout) { Seq& q = *seq[i]; vout.assign(48 * q.S.lay.Nc, 0.0f); aout.assign(64 * q.S.lay.GN[1], 0.0f); for (auto& r : res) r->begin_round(1);
    std::vector<std::thread> th; for (int r = 0; r < NR; ++r) th.emplace_back([&, r] { q.cx[r]->run(video, audio, text, timestep, &vout, &aout); }); for (auto& t : th) t.join(); }
  // both sequences at once (same latents, two prompts): eight host threads, the two sequences' kernels interleave on every card
  void forward_pair(const float* video, const float* audio, const float* text0, const float* text1, float timestep, VF& v0, VF& a0, VF& v1, VF& a1) {
    const float* tx[2] = {text0, text1}; VF* vo[2] = {&v0, &v1}; VF* ao[2] = {&a0, &a1}; std::vector<std::thread> th; for (auto& r : res) r->begin_round(2);
    for (int i = 0; i < 2; ++i) { Seq& q = *seq[i]; vo[i]->assign(48 * q.S.lay.Nc, 0.0f); ao[i]->assign(64 * q.S.lay.GN[1], 0.0f); for (int r = 0; r < NR; ++r) th.emplace_back([&, i, r] { seq[i]->cx[r]->run(video, audio, tx[i], timestep, vo[i], ao[i]); }); }
    for (auto& t : th) t.join(); }
};
}  // namespace m2
