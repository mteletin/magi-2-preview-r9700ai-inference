// MAGI-2 refiner (the 1080p stage) on 1, 2 or 4 GPUs.
//
// The refiner is a plain residual transformer whose video queries attend only to a window of neighbouring blocks plus the text
// (mref/refiner.hpp has the semantics). Every stage except attention is row-wise, and attention needs only nearby rows, so the
// work is split by POSITION: the blocks are ordered by their column along the longer spatial axis, each card owns a contiguous
// run of that order with all its rows (state, linears, MLP, its queries), and per layer it receives from its neighbours only the
// quantised keys and values of the blocks within two columns of its border (the window radius). All weights are resident on
// every card.
//   - Rows are laid out in tiles of 128 slots = one attention block (8x4x4 positions, valid ones first, phantom slots after).
//     Phantom slots are computed like rows but never used as keys and never read back.
//   - Text rows are few and are kept on EVERY card (same values everywhere), so text keys are local to every video query.
//   - A text query attends to every key of the clip. Each card computes its part of that sum over its own columns and the parts
//     are merged on the host. The parts are always the same four ranges of blocks (NP, cut for equal cost), whatever the number
//     of cards, and they are merged in the same order, so 1, 2 and 4 cards give bit-identical results.
//   - V is quantised per channel against the maximum over all rows: one small max-reduction across cards per layer.
// Per layer and card: three short synchronisation points (V maxima; border keys/values, ~36 MB each way at 1080p; text parts).
// Numerics: W8A8 linears and INT8 attention as in the preview engine. Activation scales: one per row for QKV and up-gate (inputs
// straight from an RMSNorm), one per (row, 256 columns) for the output projection (gated heads differ in size) and for down
// (SwiGLU output, rotated only in groups of 4). The residual state is fp32 as in the reference; branch outputs are bf16.
#pragma once
#include "engine4.hpp"
#include "../refiner/refiner_k.hpp"
#include "mref/refiner.hpp"
#include <memory>
namespace rf {
using m2::VF; using m2::dalloc; using m2::dup; using m2::down; using m2::now_ms; using m2::par_for; using mref::magi2::EPS;
using rk::HID; using rk::HQ; using rk::HKV; using rk::D; using rk::NQKV; using rk::TB; using rk::MLP; using rk::MLPK; using rk::MLPG; using rk::NG;
constexpr int NP = 4, NBW = 125, CH = 16384;   // canonical parts of the column axis; blocks in a full window; MLP row chunk
constexpr long TKV = (long)HKV * TB * D;        // bytes of K (or V) per key tile

// ---------------------------------------------------------------------------------------------------------------- geometry (host)
// Tiles in canonical order: g = (column * nbt + bt) * ncr + cr, column = block index along the longer spatial axis. The clip is
// cut into NP parts, contiguous in that order, of equal estimated cost (a tile costs its row-wise work plus attention over its
// window; edge tiles have smaller windows). Cuts fall between (column, bt) strips.
struct Geo { long T = 0, H = 0, W = 0, nt = 0, P[NP + 1] = {}; int ax = 2, nbt = 0, ncr = 0, ncol = 0, cpb = 0;
  Geo() {}
  // wt: relative speed of the cards that will own the parts (a card at its thermal limit runs slower); nullptr = equal parts
  Geo(long t, long h, long w, int ntail = 1, const double* wt = nullptr) : T(t), H(h), W(w) { using namespace mref::refiner; const Blocks B(t, h, w); ax = B.nb[1] > B.nb[2] ? 1 : 2; nbt = (int)B.nb[0]; ncol = (int)B.nb[ax]; ncr = (int)B.nb[3 - ax]; cpb = nbt * ncr; nt = (long)ncol * cpb;
    auto span = [](int i, int n, int r) { return std::min(n - 1, i + r) - std::max(0, i - r) + 1; };
    const long ns = (long)ncol * nbt; std::vector<double> cs(ns + 1, 0.0);   // cost prefix over strips; 0.0051 = measured attention cost of one key tile relative to a tile's row-wise work (results/gpu_refiner_bench_1080p_first.txt)
    for (long s = 0; s < ns; ++s) { double c = 0; for (int cr = 0; cr < ncr; ++cr) c += 1.0 + 0.0051 * (span((int)(s / nbt), ncol, RAD[ax]) * span((int)(s % nbt), nbt, RAD[0]) * span(cr, ncr, RAD[3 - ax]) + ntail); cs[s + 1] = cs[s] + c; }
    double wsum = 0, wacc = 0; for (int p = 0; p < NP; ++p) wsum += wt ? wt[p] : 1.0;
    P[0] = 0; P[NP] = nt; for (int p = 1; p < NP; ++p) { wacc += wt ? wt[p - 1] : 1.0; const double target = cs[ns] * wacc / wsum; long s = (long)(std::lower_bound(cs.begin(), cs.end(), target) - cs.begin()); if (s > 0 && target - cs[s - 1] < cs[s] - target) --s; P[p] = std::max(P[p - 1], std::min(ns, s) * ncr); } }
  void coord(long g, int& col, int& bt, int& cr) const { col = (int)(g / cpb); bt = (int)((g % cpb) / ncr); cr = (int)(g % ncr); }
  long gblock(const mref::refiner::Blocks& B, long g) const { int col, bt, cr; coord(g, col, bt, cr); long c[3]; c[0] = bt; c[ax] = col; c[3 - ax] = cr; return B.id(c[0], c[1], c[2]); }
  // tiles [lo, hi) that the windows of tiles [a, b) can reach: whole columns from two before the first to two after the last
  void reach(long a, long b, long& lo, long& hi) const { const int r = mref::refiner::RAD[ax]; if (b <= a) { lo = hi = a; return; } lo = std::max(0L, a / cpb - r) * cpb; hi = std::min((long)ncol, (b - 1) / cpb + r + 1) * cpb; } };
// one card's share: tiles [a, b) = parts [p0, p1); its key tiles are [lo, hi) (own tiles plus the neighbours' tiles within reach)
struct RankGeo { int p0 = 0, p1 = 0; long a = 0, b = 0, lo = 0, hi = 0, own_t = 0, hl_t = 0, hr_t = 0, vt = 0, vrows = 0;
  std::vector<int> tok /*[vrows] raster token of each own slot, -1 = phantom*/, nval /*[vt] valid keys per local video key tile*/, nbr /*[own_t][NBW] window of each own tile, local key tiles*/, cnt;
  RankGeo() {}
  RankGeo(const Geo& g, int r, int R) { using namespace mref::refiner; const Blocks B(g.T, g.H, g.W); p0 = r * NP / R; p1 = (r + 1) * NP / R; a = g.P[p0]; b = g.P[p1]; g.reach(a, b, lo, hi);
    own_t = b - a; hl_t = a - lo; hr_t = hi - b; vt = hi - lo; vrows = own_t * TB;
    for (long t = lo; t < hi; ++t) { const std::vector<int> tk = B.tokens(g.gblock(B, t)); nval.push_back((int)tk.size()); if (t >= a && t < b) for (int s = 0; s < TB; ++s) tok.push_back(s < (int)tk.size() ? tk[s] : -1); }
    nbr.assign((size_t)own_t * NBW, 0); cnt.assign(own_t, 0);
    for (long t = a; t < b; ++t) { int col, bt, cr, n = 0; g.coord(t, col, bt, cr);
      for (int ca = std::max(0, col - RAD[g.ax]); ca <= std::min(g.ncol - 1, col + RAD[g.ax]); ++ca) for (int tb = std::max(0, bt - RAD[0]); tb <= std::min(g.nbt - 1, bt + RAD[0]); ++tb)
        for (int cc = std::max(0, cr - RAD[3 - g.ax]); cc <= std::min(g.ncr - 1, cr + RAD[3 - g.ax]); ++cc) nbr[(t - a) * NBW + n++] = (int)(((long)ca * g.nbt + tb) * g.ncr + cc - lo);
      cnt[t - a] = n; } } };

// ---------------------------------------------------------------------------------------------------------------- shared by the cards of one forward
// Border exchange: card s publishes (downloads to host memory) the two ends of its own range that other cards can reach, zone 0 at
// its start (for the cards before it) and zone 1 at its end (for the cards after it); every card then uploads the pieces of its
// reach that lie in other cards' ranges. Seg: tiles [g0, g0 + n) taken from zone `side` of card `src`.
struct Seg { int src, side; long off, dst, n; };
struct Shared { int R = 1; std::unique_ptr<m2::Barrier> bar; std::vector<unsigned> hvm[4]; char *hK[4][2] = {}, *hV[4][2] = {}; float* hS[4][2] = {}; long z0[4][2] = {}, zn[4][2] = {}; VF hpo[NP + 1], hpm[NP + 1], hpd[NP + 1];
  std::function<void(int layer, int rank)> hook;   // validation: after the pre-adapter (-1) and after every layer, the card's own kernels finished
  ~Shared() { free_host(); }
  void free_host() { for (int r = 0; r < 4; ++r) for (int s = 0; s < 2; ++s) { free(hK[r][s]); free(hV[r][s]); free(hS[r][s]); hK[r][s] = hV[r][s] = nullptr; hS[r][s] = nullptr; zn[r][s] = 0; } }
  static char* halloc(size_t n) { return (char*)aligned_alloc(4096, (n + 4095) / 4096 * 4096 + 4096); }
  void alloc_host(const Geo& g, long tail_rows) { free_host(); long a[4], b[4], lo[4], hi[4]; for (int r = 0; r < R; ++r) { a[r] = g.P[r * NP / R]; b[r] = g.P[(r + 1) * NP / R]; g.reach(a[r], b[r], lo[r], hi[r]); }
    for (int s = 0; s < R; ++s) { long y = a[s], x = b[s]; for (int r = 0; r < s; ++r) y = std::max(y, std::min(b[s], hi[r])); for (int r = s + 1; r < R; ++r) x = std::min(x, std::max(a[s], lo[r]));
      z0[s][0] = a[s]; zn[s][0] = y - a[s]; z0[s][1] = x; zn[s][1] = b[s] - x; hvm[s].assign(HKV * D, 0);
      for (int k = 0; k < 2; ++k) if (zn[s][k] > 0) { hK[s][k] = halloc(zn[s][k] * TKV); hV[s][k] = halloc(zn[s][k] * TKV); hS[s][k] = (float*)halloc(zn[s][k] * HKV * 8 * 4); } }
    for (int p = 0; p <= NP; ++p) { hpo[p].assign((size_t)tail_rows * HQ * D, 0.0f); hpm[p].assign((size_t)tail_rows * HQ, 0.0f); hpd[p].assign((size_t)tail_rows * HQ, 0.0f); } }
  // the pieces of card r's reach [lo, hi) outside its own range [a, b)
  std::vector<Seg> segments(const Geo& g, int r) const { std::vector<Seg> v; long a = g.P[r * NP / R], b = g.P[(r + 1) * NP / R], lo, hi; g.reach(a, b, lo, hi);
    for (int s = 0; s < R; ++s) { if (s == r) continue; const long as = g.P[s * NP / R], bs = g.P[(s + 1) * NP / R]; const int side = s < r ? 1 : 0; const long g0 = std::max(s < r ? lo : b, as), g1 = std::min(s < r ? a : hi, bs);
      if (g1 > g0) { if (g0 < z0[s][side] || g1 > z0[s][side] + zn[s][side]) throw std::runtime_error("refiner: border zone does not cover a neighbour's reach"); v.push_back({s, side, g0 - z0[s][side], g0 - lo, g1 - g0}); } }
    return v; } };

struct RLin { int N = 0, K = 0; int8_t* w[3] = {}; float* ws[3] = {}; };
struct RLayer { float *gattn[3] = {}, *gmlp[3] = {}, *qn[3] = {}, *kn[3] = {}; __bf16* wg[3] = {}; RLin qkv, proj, upg, dwn; };   // by modality: 0 = video, 2 = text (same pointers when the layer shares its weights)
struct Reg { int m; long r0, n, kt0; };   // rows [r0, r0 + n) of one modality; kt0 = its first key tile

// ---------------------------------------------------------------------------------------------------------------- one card
struct Rank {
  int me = 0, dev = 0, R = 1; Shared* S = nullptr; Geo geo; RankGeo G; std::vector<Seg> segs; std::vector<RLayer> L; float *wtv = nullptr, *wtt = nullptr, *vb = nullptr, *tb = nullptr, *wf = nullptr; size_t resident = 0; VF bands;
  // work buffers (sized by set_shape for the longest text)
  std::vector<void*> allocs; long rows_max = 0, tail_max = 0; int npart = 0;
  float *x = nullptr, *xs, *xs2, *xs3, *gt, *sq, *ksc, *vin, *rr, *y, *po, *pm, *pd, *rcv, *rsv; __bf16 *xn, *qkv, *ao, *mo, *act; int8_t *Xq, *q2, *q8, *k8, *vt8; unsigned* vm;
  struct Seq { long Lt = 0, rows = 0; int ntail = 0, lstride = 0, pcount[NP + 1] = {}; int *list = nullptr, *cnt = nullptr, *nval = nullptr, *plist[NP + 1] = {}; float *rct = nullptr, *rst = nullptr, *txt = nullptr; unsigned char* valid = nullptr; };
  std::vector<Seq> seqs; const Seq* q = nullptr;
  // One activation scale per row for the QKV and up-gate inputs (normalised vectors: the groups of a row have similar size), which
  // lets those two products use the 4x4 wave tile: 14-17% faster, output error unchanged within noise (C067). false = per (row, 256-group).
  bool row_q = true, row_u = true;
  bool timing = false; std::map<std::string, double> tm; std::vector<std::string> tm_order;
  template <class F> void st(const char* nm, F f) { if (!timing) { f(); return; } CHECK(hipDeviceSynchronize()); const double t0 = now_ms(); f(); CHECK(hipDeviceSynchronize()); if (!tm.count(nm)) tm_order.push_back(nm); tm[nm] += now_ms() - t0; }
  std::vector<void*> res_allocs;
  template <class T> T* res(const std::vector<T>& v) { resident += v.size() * sizeof(T); T* p = dup(v); res_allocs.push_back(p); return p; }
  template <class T> T* res(const T* h, size_t n) { resident += n * sizeof(T); T* p = dup(h, n); res_allocs.push_back(p); return p; }
  void free_resident() { CHECK(hipDeviceSynchronize()); for (void* p : res_allocs) CHECK(hipFree(p)); res_allocs.clear(); resident = 0; }
  bool part_on(int p) const { return p == NP || geo.P[p + 1] > geo.P[p]; }   // parts that exist for this clip (a grid narrower than four columns leaves some empty)
  std::vector<Reg> regs() const { return {{0, 0, G.vrows, G.hl_t}, {2, G.vrows, (long)q->ntail * TB, G.vt}}; }

  // ------------------------------------------------------------------ layout + buffers (device current)
  void set_shape(const Geo& g, const std::vector<long>& lts, const mref::magi2::Rope* ropes /*one per text length, rows = raster video then text*/) { geo = g; G = RankGeo(g, me, R); segs = S->segments(g, me); m2::g_alloc_log = &allocs; seqs.clear(); tail_max = 0;
    const long Nv = g.T * g.H * g.W; VF rc((size_t)G.vrows * 48, 1.0f), rs((size_t)G.vrows * 48, 0.0f);
    for (long s = 0; s < G.vrows; ++s) if (G.tok[s] >= 0) { memcpy(&rc[s * 48], &ropes[0].cs[(size_t)G.tok[s] * 48], 48 * 4); memcpy(&rs[s * 48], &ropes[0].sn[(size_t)G.tok[s] * 48], 48 * 4); }
    rcv = dup(rc); rsv = dup(rs); npart = G.p1 - G.p0 + (me == 0 ? 1 : 0);
    for (size_t i = 0; i < lts.size(); ++i) { Seq s; s.Lt = lts[i]; s.ntail = (int)((s.Lt + TB - 1) / TB); const long tr = (long)s.ntail * TB; s.rows = G.vrows + tr; tail_max = std::max(tail_max, tr); s.lstride = NBW + s.ntail;
      std::vector<int> list((size_t)G.own_t * s.lstride, 0), cnt(G.own_t), nval(G.nval);
      for (int j = 0; j < s.ntail; ++j) nval.push_back((int)std::min<long>(TB, s.Lt - (long)j * TB));
      for (long t = 0; t < G.own_t; ++t) { int n = G.cnt[t]; memcpy(&list[t * s.lstride], &G.nbr[t * NBW], n * 4); for (int j = 0; j < s.ntail; ++j) list[t * s.lstride + n++] = (int)G.vt + j; cnt[t] = n; }
      s.list = dup(list); s.cnt = dup(cnt); s.nval = dup(nval);
      for (int p = G.p0; p < G.p1; ++p) { std::vector<int> pl; for (long t = g.P[p]; t < g.P[p + 1]; ++t) pl.push_back((int)(t - G.lo)); s.pcount[p] = (int)pl.size(); s.plist[p] = dup(pl.empty() ? std::vector<int>(1, 0) : pl); }
      if (me == 0) { std::vector<int> pl; for (int j = 0; j < s.ntail; ++j) pl.push_back((int)G.vt + j); s.pcount[NP] = s.ntail; s.plist[NP] = dup(pl); }
      VF tc((size_t)tr * 48, 1.0f), ts((size_t)tr * 48, 0.0f); memcpy(tc.data(), &ropes[i].cs[(size_t)Nv * 48], (size_t)s.Lt * 48 * 4); memcpy(ts.data(), &ropes[i].sn[(size_t)Nv * 48], (size_t)s.Lt * 48 * 4); s.rct = dup(tc); s.rst = dup(ts);
      std::vector<unsigned char> va(s.rows, 0); for (long r = 0; r < G.vrows; ++r) va[r] = G.tok[r] >= 0; for (long r = 0; r < s.Lt; ++r) va[G.vrows + r] = 1; s.valid = dup(va);
      s.txt = dalloc<float>((size_t)tr * 5120); CHECK(hipMemset(s.txt, 0, (size_t)tr * 5120 * 4)); seqs.push_back(s); }
    rows_max = G.vrows + tail_max; const long rm = rows_max, kt = G.vt + tail_max / TB;
    x = dalloc<float>(rm * HID); xs = dalloc<float>(rm * NG); xs2 = dalloc<float>(rm * NG); xs3 = dalloc<float>((size_t)CH * MLPG); gt = dalloc<float>(rm * HQ); sq = dalloc<float>(rm * HQ); ksc = dalloc<float>(kt * HKV * 8);
    vin = dalloc<float>(G.vrows * 48); rr = dalloc<float>(G.vrows); y = dalloc<float>(G.vrows * 48); po = dalloc<float>((size_t)npart * tail_max * HQ * D); pm = dalloc<float>((size_t)npart * tail_max * HQ); pd = dalloc<float>((size_t)npart * tail_max * HQ);
    xn = dalloc<__bf16>(rm * HID); qkv = dalloc<__bf16>(rm * NQKV); ao = dalloc<__bf16>(rm * HID); mo = dalloc<__bf16>(rm * HID); act = dalloc<__bf16>((size_t)CH * MLP);
    Xq = dalloc<int8_t>(rm * HID); q2 = dalloc<int8_t>((size_t)CH * MLPK); q8 = dalloc<int8_t>(rm * HQ * D); k8 = dalloc<int8_t>(kt * TKV); vt8 = dalloc<int8_t>(kt * TKV); vm = dalloc<unsigned>(HKV * D);
    m2::g_alloc_log = nullptr; q = &seqs[0]; }
  void clear_shape() { CHECK(hipDeviceSynchronize()); for (void* p : allocs) CHECK(hipFree(p)); allocs.clear(); seqs.clear(); x = nullptr; q = nullptr; }
  void set_text(int seq, const float* text) { CHECK(hipMemcpy(seqs[seq].txt, text, (size_t)seqs[seq].Lt * 5120 * 4, hipMemcpyHostToDevice)); }

  // ------------------------------------------------------------------ stages
  // row = false: activation scales per (row, 256-group) (2x4 wave tile); row = true: one scale per row (4x4 wave tile, M tile still 128 rows)
  void gemm(const RLin& Ln, int m, const int8_t* cq, const float* xsg, __bf16* c, long ldc, long n, bool sg, bool row = false) { g8::GemmArgs a{cq, Ln.w[m], xsg, Ln.ws[m], c, (int)n, Ln.N, Ln.K, ldc};
    if (row) { if (sg) g8::launch_gemm_v3<4, 4, 2, 4, 0, 0, 1, 0, 0, 1>(a); else g8::launch_gemm_v3<4, 4, 2, 4, 0, 0, 1, 0, 0, 0>(a); return; }
    if (sg) g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 1>(a); else g8::launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1, 0>(a); }
  void sweep(const __bf16* add, float* const* gain, __bf16* xno, bool row) { for (const Reg& r : regs()) { const unsigned nb = (unsigned)((r.n + 7) / 8); float* xa = x + r.r0 * HID; const __bf16* ad = add ? add + r.r0 * HID : nullptr; __bf16* xo = xno ? xno + r.r0 * HID : nullptr;
      if (row) rk::in_rotq<0><<<nb, 256>>>(xa, ad, gain[r.m], Xq + r.r0 * HID, xs + r.r0, xo, (int)r.n, EPS); else rk::in_rotq<1><<<nb, 256>>>(xa, ad, gain[r.m], Xq + r.r0 * HID, xs + r.r0 * NG, xo, (int)r.n, EPS); } }
  void wait_all() { if (S->R > 1) S->bar->wait(); }
  void attention(const RLayer& d) { const float scale = 1.0f / std::sqrt((float)D); const __bf16* Kp = qkv + HID; const __bf16* Vp = qkv + HID + HKV * D; const long tr = (long)q->ntail * TB;
    st("gates + QKV", [&] { for (const Reg& r : regs()) { lk::smalln_gemm<<<(unsigned)((r.n + lk::SN_BMR - 1) / lk::SN_BMR), lk::SN_NTH>>>(xn + r.r0 * HID, HID, d.wg[r.m], 1, nullptr, gt + r.r0 * HQ, HQ, (int)r.n, HQ, HID);
        gemm(d.qkv, r.m, Xq + r.r0 * HID, xs + r.r0 * (row_q ? 1 : NG), qkv + r.r0 * NQKV, NQKV, r.n, false, row_q); } });
    st("q/k/v prep", [&] { CHECK(hipMemsetAsync(vm, 0, HKV * D * 4, 0)); rk::vmax<<<dim3(64, HKV), 128>>>(Vp, NQKV, q->valid, vm, (int)q->rows);
      for (const Reg& r : regs()) { const float* rc = r.m ? q->rct : rcv; const float* rs = r.m ? q->rst : rsv;
        rk::q_prep<<<(unsigned)((r.n * HQ + 7) / 8), 256>>>(qkv + r.r0 * NQKV, NQKV, d.qn[r.m], rc, rs, q8 + r.r0 * HQ * D, sq + r.r0 * HQ, (int)r.n, EPS);
        rk::k_prep<<<dim3((unsigned)(r.n / 16), HKV), 512>>>(Kp + r.r0 * NQKV, NQKV, d.kn[r.m], rc, rs, k8 + r.kt0 * TKV, ksc + r.kt0 * HKV * 8, EPS); } });
    st("sync: V maxima", [&] { if (S->R > 1) { CHECK(hipMemcpy(S->hvm[me].data(), vm, HKV * D * 4, hipMemcpyDeviceToHost)); wait_all(); std::vector<unsigned> g(HKV * D, 0); for (int r = 0; r < S->R; ++r) for (int i = 0; i < HKV * D; ++i) g[i] = std::max(g[i], S->hvm[r][i]);
        CHECK(hipMemcpy(vm, g.data(), HKV * D * 4, hipMemcpyHostToDevice)); } });
    st("q/k/v prep", [&] { for (const Reg& r : regs()) rk::vt_prep<<<dim3((unsigned)(r.n / TB), HKV), 256>>>(Vp + r.r0 * NQKV, NQKV, vm, vt8 + r.kt0 * TKV); });
    st("sync: border keys and values", [&] { if (S->R == 1) return;
        for (int k = 0; k < 2; ++k) if (S->zn[me][k] > 0) { const long t0 = S->z0[me][k] - G.lo; const size_t nb = S->zn[me][k] * TKV; CHECK(hipMemcpy(S->hK[me][k], k8 + t0 * TKV, nb, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(S->hV[me][k], vt8 + t0 * TKV, nb, hipMemcpyDeviceToHost));
          CHECK(hipMemcpy(S->hS[me][k], ksc + t0 * HKV * 8, S->zn[me][k] * HKV * 8 * 4, hipMemcpyDeviceToHost)); }
        wait_all();
        for (const Seg& g : segs) { const size_t nb = g.n * TKV; CHECK(hipMemcpy(k8 + g.dst * TKV, S->hK[g.src][g.side] + g.off * TKV, nb, hipMemcpyHostToDevice)); CHECK(hipMemcpy(vt8 + g.dst * TKV, S->hV[g.src][g.side] + g.off * TKV, nb, hipMemcpyHostToDevice));
          CHECK(hipMemcpy(ksc + g.dst * HKV * 8, S->hS[g.src][g.side] + g.off * HKV * 8, g.n * HKV * 8 * 4, hipMemcpyHostToDevice)); } });
    rk::WArgs a{q8, sq, k8, ksc, vt8, vm, q->list, q->cnt, q->nval, q->lstride, 0, 0, xn, nullptr, nullptr, nullptr, scale};
    st("attention: video queries", [&] { rk::attn_win<0><<<dim3((unsigned)G.own_t, HQ), 256>>>(a); });
    // text queries: this card's parts of the sum over all keys, then the merge of all parts (same on every card)
    std::vector<int> parts; for (int p = G.p0; p < G.p1; ++p) parts.push_back(p); if (me == 0) parts.push_back(NP);
    st("attention: text queries", [&] { for (size_t i = 0; i < parts.size(); ++i) { const int p = parts[i]; if (!q->pcount[p]) continue; rk::WArgs b = a; b.list = q->plist[p]; b.cnt = nullptr; b.lstride = 0; b.ncommon = q->pcount[p]; b.qt0 = (int)G.own_t;
          b.po = po + i * tail_max * HQ * D; b.pm = pm + i * tail_max * HQ; b.pd = pd + i * tail_max * HQ; rk::attn_win<1><<<dim3((unsigned)q->ntail, HQ), 256>>>(b); } });
    st("sync: text parts", [&] { for (size_t i = 0; i < parts.size(); ++i) { const int p = parts[i]; if (!q->pcount[p]) continue; CHECK(hipMemcpy(S->hpo[p].data(), po + i * tail_max * HQ * D, (size_t)tr * HQ * D * 4, hipMemcpyDeviceToHost));
          CHECK(hipMemcpy(S->hpm[p].data(), pm + i * tail_max * HQ, (size_t)tr * HQ * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(S->hpd[p].data(), pd + i * tail_max * HQ, (size_t)tr * HQ * 4, hipMemcpyDeviceToHost)); }
        wait_all(); const std::vector<unsigned> gv = down(vm, HKV * D); std::vector<__bf16> out((size_t)tr * HID);
        par_for(tr, [&](long t) { for (int h = 0; h < HQ; ++h) { const size_t qh = (size_t)t * HQ + h; float M = -INFINITY; for (int p = 0; p <= NP; ++p) if (part_on(p)) M = std::max(M, S->hpm[p][qh]);
            double den = 0; double acc[D] = {0}; for (int p = 0; p <= NP; ++p) { if (!part_on(p)) continue; const double f = std::exp2((double)S->hpm[p][qh] - M); den += f * S->hpd[p][qh]; const float* o = &S->hpo[p][qh * D]; for (int e = 0; e < D; ++e) acc[e] += f * o[e]; }
            const double inv = 1.0 / (den * 127.0); for (int e = 0; e < D; ++e) { unsigned u = gv[(h / rk::GQ) * D + e]; float vmf; memcpy(&vmf, &u, 4); out[(size_t)t * HID + h * D + e] = (__bf16)(float)(acc[e] * inv * vmf); } } });
        CHECK(hipMemcpy(xn + G.vrows * HID, out.data(), out.size() * 2, hipMemcpyHostToDevice)); });
    st("gate + output projection", [&] { for (const Reg& r : regs()) { g8::rotq8<16, 1><<<(unsigned)r.n, 32>>>(xn + r.r0 * HID, Xq + r.r0 * HID, xs2 + r.r0 * NG, HID, HID, TB, gt + r.r0 * HQ);
        gemm(d.proj, r.m, Xq + r.r0 * HID, xs2 + r.r0 * NG, ao + r.r0 * HID, HID, r.n, false); } }); }
  void mlp(const RLayer& d) { st("MLP (up/gate + SwiGLU, down)", [&] { for (const Reg& r : regs()) for (long c0 = 0; c0 < r.n; c0 += CH) { const long n = std::min<long>(CH, r.n - c0), r0 = r.r0 + c0;
        gemm(d.upg, r.m, Xq + r0 * HID, xs + r0 * (row_u ? 1 : NG), act, MLP, n, true, row_u); rk::g4_rotq<<<(unsigned)((n + 7) / 8), 256>>>(act, MLP, q2, xs3, (int)n, MLP, MLPG); gemm(d.dwn, r.m, q2, xs3, mo + r0 * HID, HID, n, false); } }); }

  // ------------------------------------------------------------------ forward of this card's share. video [48][Nv] (the whole latent), vout likewise
  void forward(int seq, const float* video, float* vout) { q = &seqs[seq]; const long Nv = geo.T * geo.H * geo.W, tr = (long)q->ntail * TB; VF vh((size_t)G.vrows * 48, 0.0f);
    par_for(G.vrows, [&](long s) { const int t = G.tok[s]; if (t >= 0) for (int c = 0; c < 48; ++c) vh[s * 48 + c] = video[(size_t)c * Nv + t]; });
    CHECK(hipMemcpy(vin, vh.data(), vh.size() * 4, hipMemcpyHostToDevice));
    st("pre-adapter", [&] { rk::pre<<<(unsigned)((G.vrows * (HID / 8) + 255) / 256), 256>>>(vin, wtv, vb, x, (int)G.vrows, 48); rk::pre<<<(unsigned)((tr * (HID / 8) + 255) / 256), 256>>>(q->txt, wtt, tb, x + G.vrows * HID, (int)tr, 5120); });
    if (S->hook) { CHECK(hipDeviceSynchronize()); S->hook(-1, me); }
    for (int li = 0; li < mref::refiner::LAYERS; ++li) { const RLayer& d = L[li];
      st("state sweep + quantise", [&] { sweep(li ? mo : nullptr, d.gattn, xn, row_q); }); attention(d);
      st("state sweep + quantise", [&] { sweep(ao, d.gmlp, nullptr, row_u); }); mlp(d);
      if (S->hook) { CHECK(hipDeviceSynchronize()); S->hook(li, me); } }
    st("post-adapter", [&] { rk::post_rms<<<(unsigned)((G.vrows + 7) / 8), 256>>>(x, mo, rr, (int)G.vrows, EPS); rk::post_proj<<<(unsigned)((G.vrows * 48 + 255) / 256), 256>>>(x, mo, wf, rr, y, (int)G.vrows); });
    const VF yh = down(y, (size_t)G.vrows * 48); par_for(G.vrows, [&](long s) { const int t = G.tok[s]; if (t >= 0) for (int c = 0; c < 48; ++c) vout[(size_t)c * Nv + t] = yh[s * 48 + c]; }); }
  // residual state of this card's rows after layer li (hook): x + pending MLP output, [rows][4096]
  VF state(bool with_mlp) { const long n = q->rows; VF h = down(x, (size_t)n * HID); if (with_mlp) { const std::vector<__bf16> b = down(mo, (size_t)n * HID); for (size_t i = 0; i < h.size(); ++i) h[i] += (float)b[i]; } return h; }
};

// ---------------------------------------------------------------------------------------------------------------- the refiner
struct Refiner { mref::Checkpoint& ck; std::vector<std::unique_ptr<Rank>> cards; Shared S; Geo geo; mref::refiner::Adapters A; std::vector<long> lts; bool built = false;
  std::vector<double> weights;   // optional relative speed per part (NP values); results stay deterministic for a given setting, but differ in the last bits between settings
  Refiner(mref::Checkpoint& c, const std::vector<int>& devs) : ck(c) { S.R = (int)devs.size(); if (S.R != 1 && S.R != 2 && S.R != 4) throw std::runtime_error("refiner: 1, 2 or 4 cards"); S.bar = std::make_unique<m2::Barrier>(S.R);
    for (int r = 0; r < S.R; ++r) { cards.push_back(std::make_unique<Rank>()); cards[r]->me = r; cards[r]->dev = devs[r]; cards[r]->R = S.R; cards[r]->S = &S; cards[r]->L.resize(mref::refiner::LAYERS); } }
  ~Refiner() { for (auto& k : cards) { if (hipSetDevice(k->dev) != hipSuccess) continue; if (k->x) k->clear_shape(); k->free_resident(); } }   // returns all device memory (weights and work buffers)
  int R() const { return S.R; }
  template <class F> void each(F f) { std::vector<std::thread> th; for (int r = 0; r < S.R; ++r) th.emplace_back([&, r] { CHECK(hipSetDevice(cards[r]->dev)); f(*cards[r]); }); for (auto& t : th) t.join(); }
  // weights in kernel layout: [N/256][K/64][256][64], K transposed inside each 256-group for the ConvRot-256 linears (as rotq8 writes
  // the activations), natural order and zero padding to 11008 columns for down_proj (Hadamard-4 input)
  static std::vector<int8_t> tile_w(const mref::Q35Lin& l, long Kp, bool tr) { const long N = l.N, K = l.K, Nt = (N + 255) / 256 * 256, nkb = Kp / 64; std::vector<int8_t> Wt((size_t)Nt * Kp, 0);
    par_for(N, [&](long n) { for (long k = 0; k < K; ++k) { long kk = k; if (tr) { const long kin = k % 256; kk = k - kin + 16 * (kin % 16) + kin / 16; } Wt[((size_t)(n / 256) * nkb + kk / 64) * (256 * 64) + (size_t)(n % 256) * 64 + kk % 64] = l.q[n * K + k]; } }); return Wt; }
  void build() { using namespace mref::refiner; mref::magi2::Weights W(ck); A = mref::refiner::load_adapters(W);
    auto plus1 = [](const float* p, int n) { VF v(p, p + n); for (auto& e : v) e += 1.0f; return v; };
    for (int li = 0; li < LAYERS; ++li) { const LayerW l = mref::refiner::load_layer(W, li); const int nm = l.mm ? 3 : 1;
      for (int m = 0; m < nm; ++m) { if (m == 1) continue;   // the audio copy of the multi-modality layers is never used (no audio tokens)
        const std::vector<int8_t> tq = tile_w(l.qkv[m], HID, true), tp = tile_w(l.proj[m], HID, true), tu = tile_w(l.up_gate[m], HID, true), td = tile_w(l.down[m], MLPK, false);
        const std::vector<__bf16> wg = m2::Engine::tile_small(l.lin_g[m], HQ, HID, 1); const VF ga = plus1(l.attn_pre.data() + (size_t)m * HID, HID), gm = plus1(l.mlp_pre.data() + (size_t)m * HID, HID), qn = plus1(l.q_norm.data() + (size_t)m * D, D), kn = plus1(l.k_norm.data() + (size_t)m * D, D);
        each([&](Rank& k) { RLayer& d = k.L[li]; d.qkv.N = NQKV; d.qkv.K = HID; d.proj.N = HID; d.proj.K = HID; d.upg.N = 2 * MLP; d.upg.K = HID; d.dwn.N = HID; d.dwn.K = MLPK;
          d.qkv.w[m] = k.res(tq); d.qkv.ws[m] = k.res(l.qkv[m].s, NQKV); d.proj.w[m] = k.res(tp); d.proj.ws[m] = k.res(l.proj[m].s, HID); d.upg.w[m] = k.res(tu); d.upg.ws[m] = k.res(l.up_gate[m].s, 2 * MLP); d.dwn.w[m] = k.res(td); d.dwn.ws[m] = k.res(l.down[m].s, HID);
          d.wg[m] = k.res(wg); d.gattn[m] = k.res(ga); d.gmlp[m] = k.res(gm); d.qn[m] = k.res(qn); d.kn[m] = k.res(kn);
          if (nm == 1) { d.qkv.w[2] = d.qkv.w[0]; d.qkv.ws[2] = d.qkv.ws[0]; d.proj.w[2] = d.proj.w[0]; d.proj.ws[2] = d.proj.ws[0]; d.upg.w[2] = d.upg.w[0]; d.upg.ws[2] = d.upg.ws[0]; d.dwn.w[2] = d.dwn.w[0]; d.dwn.ws[2] = d.dwn.ws[0];
            d.wg[2] = d.wg[0]; d.gattn[2] = d.gattn[0]; d.gmlp[2] = d.gmlp[0]; d.qn[2] = d.qn[0]; d.kn[2] = d.kn[0]; } }); } }
    auto tr = [&](const VF& w, int K) { VF o((size_t)K * HID); for (int n = 0; n < HID; ++n) for (int k = 0; k < K; ++k) o[(size_t)k * HID + n] = w[(size_t)n * K + k]; return o; };
    const VF tv = tr(A.vw, 48), tt = tr(A.tw, 5120); VF wf((size_t)48 * HID); for (int c = 0; c < 48; ++c) for (int k = 0; k < HID; ++k) wf[(size_t)c * HID + k] = (A.nv[k] + 1.0f) * A.lv[(size_t)c * HID + k];
    each([&](Rank& k) { k.wtv = k.res(tv); k.wtt = k.res(tt); k.vb = k.res(A.vb); k.tb = k.res(A.tb); k.wf = k.res(wf); k.bands = A.bands; }); built = true; }
  // latent shape of the refined clip and the text lengths of the sequences (cond, uncond)
  void set_shape(long T, long H, long W, const std::vector<long>& text_lens) { lts = text_lens; geo = Geo(T, H, W, (int)((lts[0] + TB - 1) / TB), weights.size() == NP ? weights.data() : nullptr);
    if (S.R > 1) for (int r = 0; r < S.R; ++r) if (geo.P[(r + 1) * NP / S.R] <= geo.P[r * NP / S.R]) throw std::runtime_error("refiner: the clip is too small for this many cards");
    std::vector<mref::magi2::Rope> ropes; long tmax = 0; for (long lt : lts) { ropes.push_back(mref::magi2::make_rope(mref::refiner::Layout{T, H, W, lt}.m2(), A.bands)); tmax = std::max(tmax, (lt + TB - 1) / TB * TB); }
    S.alloc_host(geo, tmax); for (int r = 0; r < S.R; ++r) { CHECK(hipSetDevice(cards[r]->dev)); cards[r]->set_shape(geo, lts, ropes.data()); } }
  void clear_shape() { for (int r = 0; r < S.R; ++r) { CHECK(hipSetDevice(cards[r]->dev)); cards[r]->clear_shape(); } S.free_host(); }
  void set_text(int seq, const float* text) { for (int r = 0; r < S.R; ++r) { CHECK(hipSetDevice(cards[r]->dev)); cards[r]->set_text(seq, text); } }
  // video [48][T*H*W] channel-major (as the sampler holds it) -> velocity, same layout
  void forward(int seq, const float* video, VF& vout) { vout.assign((size_t)48 * geo.T * geo.H * geo.W, 0.0f); each([&](Rank& k) { k.forward(seq, video, vout.data()); }); }
  void set_row_scales(bool qkv, bool upg) { for (auto& k : cards) { k->row_q = qkv; k->row_u = upg; } }
  void set_timing(bool on) { for (auto& k : cards) { k->timing = on; k->tm.clear(); k->tm_order.clear(); } }
};
}  // namespace rf
