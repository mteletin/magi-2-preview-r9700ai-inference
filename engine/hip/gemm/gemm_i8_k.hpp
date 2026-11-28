// W8A8 ConvRot linear for gfx1201 (RDNA4, wave32): y[M,N] = dequant( rotq(x)[M,K] (int8) . W[N,K]^T (int8) ) -> bf16
//
// 1) rotq8: ConvRot online rotation + per-row INT8 quantisation, done with the matrix cores.
//    The regular Hadamard H256 = H16 (x) H16 (H16 = H4 (x) H4 / 4, symmetric), so for a 256-group viewed as a 16x16 matrix G
//    (x[16a+b] = G[a][b]) the rotation is R = H16 . G . H16: two 16x16x16 bf16 WMMAs per group instead of ~200 VALU ops.
//    R comes out with lane = column n, 8 consecutive rows m; it is stored TRANSPOSED inside each group (byte 16n+m), which is
//    one contiguous 8-byte store per lane. Weights are permuted the same way once at load (dot products are unchanged).
//    The stage-1 result is rounded to bf16 before stage 2 (adds ~0.15% rms to a quantiser that itself adds ~0.9%).
// 2) gemm_i8: C^T = W . X^T so each lane owns one output row m and 8 consecutive n (one 16-byte bf16 store per accumulator).
//    Block = 256 (M) x 256 (N) x 64 (K) per iteration, 32 waves, wave tile 32x64 (2x4 accumulators, 0.75 LDS loads per WMMA),
//    next K-block prefetched into registers while the current one computes. int32 accumulation is exact.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef __bf16 v4bf __attribute__((ext_vector_type(4)));
typedef unsigned v8u __attribute__((ext_vector_type(8)));
typedef unsigned short v8us __attribute__((ext_vector_type(8)));
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
namespace g8 {
// Barrier that orders LDS only. __syncthreads() also fences GLOBAL memory: it waits for every outstanding global load and emits
// global_inv, which defeats register prefetch of the next tile (found with rocprofv3 PC sampling; comfy-kitchen does the same).
__device__ __forceinline__ void lds_barrier() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); }
__device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }
__device__ __forceinline__ v8i wmma_iu8(v2i a, v2i b, v8i c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false); }
// H16 = kron(h4, h4), h4[i][j] = -1 where i + j == 3, else +1 (comfy-kitchen _build_hadamard); normalised by 1/4 per factor of 16
// f32 -> bf16, round to nearest even on the bit pattern: 2 VALU ops per value. The language cast costs 5 (it also quiets NaNs),
// and the glue kernels are made of these conversions (engine/hip/layer/cvt_probe.hip). Identical results for every non-NaN input.
__device__ __forceinline__ v8bf f2bf(v8f v) { v8u u = (v8u)v; u += 0x7FFFu + ((u >> 16) & 1u); return (v8bf)__builtin_convertvector(u >> 16, v8us); }
// SwiGLU7 on a (gate, linear) pair: min(g, 7) * sigmoid(1.702 * g) * (clamp(u, -7, 7) + 1)
__device__ __forceinline__ float swiglu7(float g, float u) {
  g = fminf(g, 7.0f); u = fminf(fmaxf(u, -7.0f), 7.0f) + 1.0f;
  return g * u * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-1.702f * 1.4426950408889634f * g));
}
__device__ __forceinline__ float h16(int a, int b) { const float s0 = ((a >> 2) + (b >> 2) == 3) ? -1.0f : 1.0f, s1 = ((a & 3) + (b & 3) == 3) ? -1.0f : 1.0f; return s0 * s1 * 0.25f; }

// x [M][K] bf16 (row stride ldx) -> q [M][K] int8 in the transposed-group layout, xs [M] row scales (absmax/127).
// One workgroup per row: NW waves x GPW groups (GPW*NW*256 >= K). blockDim = NW*32.
// gate (optional): pre-sigmoid logits [rows][K/128]; element k is multiplied by sigmoid(gate[row][k/128]) and rounded to bf16 first
// (the attention output gate: each 256-group holds two 128-wide heads).
// GS = 1: one scale per (row, 256-group), xs [rows][K/256]. Rows whose groups differ in magnitude (gated attention output: 16x
// median spread between groups; routed-expert output: 4.5x) lose half their resolution to a per-row scale (C057).
// Slices (TP4: a rank quantises the columns of one head-owner at a time): gld = row stride of the gate table (0: K/128);
// kbs / kb0 = K-blocks per tile of the destination buffer and the slice's first K-block (0: K/64, 0); sld / s0 = row stride and
// first column of the scale table (0: K/256, 0).
template <int GPW, int GS = 0>
__global__ void rotq8(const __bf16* x, int8_t* q, float* xs, int K, long ldx, int bmr = 0, const float* gate = nullptr, int gld = 0, int kbs = 0, int kb0 = 0, int sld = 0, int s0 = 0) {
  __shared__ float wmax[32];
  const int row = blockIdx.x, wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, nw = blockDim.x / 32;
  const __bf16* xr = x + (long)row * ldx; int8_t* qr = q + (long)row * K;
  v8bf hf; for (int i = 0; i < 8; ++i) hf[i] = (__bf16)h16(col, half * 8 + i);
  v8f r[GPW]; float am = 0.0f, amg[GPW];
  for (int g = 0; g < GPW; ++g) { const int grp = wave * GPW + g; r[g] = v8f{}; amg[g] = 0.0f; if (grp * 256 >= K) continue;
    v8bf gf = *(const v8bf*)(xr + grp * 256 + 16 * col + half * 8);                // A = G: row a = col, k = b
    if (gate) { const float gs = 1.0f / (1.0f + __expf(-gate[(long)row * (gld ? gld : K / 128) + grp * 2 + (col >> 3)])); v8f t; for (int i = 0; i < 8; ++i) t[i] = (float)gf[i] * gs; gf = f2bf(t); }
    const v8f d1 = wmma_bf16(gf, hf, v8f{});                                        // G . H16
    const v8bf d1b = f2bf(d1);
    r[g] = wmma_bf16(hf, d1b, v8f{});                                               // H16 . (G . H16): lane = column n, rows half*8+i
    float ag = 0.0f; for (int i = 0; i < 8; ++i) ag = fmaxf(ag, fabsf(r[g][i]));
    if (GS) { for (int o = 16; o; o >>= 1) ag = fmaxf(ag, __shfl_xor(ag, o, 32)); amg[g] = ag; } else am = fmaxf(am, ag); }
  if (!GS) { for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
    if (nw > 1) { if (l == 0) wmax[wave] = am; lds_barrier(); for (int w = 0; w < nw; ++w) am = fmaxf(am, wmax[w]); } }
  for (int g = 0; g < GPW; ++g) { const int grp = wave * GPW + g; if (grp * 256 >= K) continue; unsigned lo = 0, hi = 0;
    const float s = fmaxf((GS ? amg[g] : am) / 127.0f, 1e-30f), inv = 1.0f / s; if (GS && l == 0) xs[(long)row * (sld ? sld : K / 256) + s0 + grp] = s;
    for (int i = 0; i < 8; ++i) { const float v = fmaf(r[g][i], inv, 128.0f); if (i < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(v, i, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(v, i - 4, hi); }
    lo ^= 0x80808080u; hi ^= 0x80808080u;   // u8(v + 128) ^ 0x80 == int8(round-half-even(v)), |v| <= 127 by construction
    int8_t* dst = bmr ? q + ((long)(row / bmr) * (kbs ? kbs : K / 64) + kb0 + grp * 4 + col / 4) * ((long)bmr * 64) + (row % bmr) * 64 + 16 * (col % 4) + half * 8 : qr + grp * 256 + 16 * col + half * 8;
    *(v2i*)dst = v2i{(int)lo, (int)hi}; }
  if (!GS && threadIdx.x == 0) xs[row] = fmaxf(am / 127.0f, 1e-30f);
}

struct GemmArgs { const int8_t* x; const int8_t* w; const float* xs; const float* ws; __bf16* c; int M, N, K; long ldc; };
// Tile configuration: wave tile = (TM*16 rows of M) x (TN*16 rows of N); block = WM x WN waves; K-block of KB bytes per iteration.
// I4 = 1: operands are packed signed 4-bit (K counts BYTES here, i.e. 2 weights per byte) and the iu4 16x16x32 instruction is used.
template <int TM, int TN, int WM, int WN, int I4 = 0>
struct Cfg { static constexpr int BMR = WM * TM * 16, BNR = WN * TN * 16, KB = 64, NTH = WM * WN * 32, CX = BMR * 4 / NTH, CW = BNR * 4 / NTH; };
template <int TM, int TN, int WM, int WN, int I4 = 0>
__global__ void gemm_i8_t(GemmArgs a) {
  typedef Cfg<TM, TN, WM, WN, I4> C; constexpr int KB = C::KB;
  __shared__ __attribute__((aligned(16))) int8_t Xs[C::BMR][KB + 8];
  __shared__ __attribute__((aligned(16))) int8_t Ws[C::BNR][KB + 8];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM;
  const int m0 = blockIdx.x * C::BMR, n0 = blockIdx.y * C::BNR;
  v4i px[C::CX], pw[C::CW];
  auto load = [&](int k0) {
    for (int j = 0; j < C::CX; ++j) { const int c = tid + j * C::NTH, r = c / 4; px[j] = (m0 + r < a.M) ? *(const v4i*)(a.x + (long)(m0 + r) * a.K + k0 + (c % 4) * 16) : v4i{0, 0, 0, 0}; }
    for (int j = 0; j < C::CW; ++j) { const int c = tid + j * C::NTH, r = c / 4; pw[j] = (n0 + r < a.N) ? *(const v4i*)(a.w + (long)(n0 + r) * a.K + k0 + (c % 4) * 16) : v4i{0, 0, 0, 0}; } };
  auto store = [&]() {
    for (int j = 0; j < C::CX; ++j) { const int c = tid + j * C::NTH; *(v4i*)&Xs[c / 4][(c % 4) * 16] = px[j]; }
    for (int j = 0; j < C::CW; ++j) { const int c = tid + j * C::NTH; *(v4i*)&Ws[c / 4][(c % 4) * 16] = pw[j]; } };
  v8i acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8i{};
  load(0);
  for (int k0 = 0; k0 < a.K; k0 += KB) {
    lds_barrier(); store(); lds_barrier();
    if (k0 + KB < a.K) load(k0 + KB);
    for (int ks = 0; ks < KB / 16; ++ks) {
      v2i xf[TM], wf[TN];
      for (int i = 0; i < TM; ++i) xf[i] = *(const v2i*)&Xs[(wm * TM + i) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) wf[j] = *(const v2i*)&Ws[(wn * TN + j) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i)
        acc[j][i] = I4 ? __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, wf[j], true, xf[i], acc[j][i], false) : wmma_iu8(wf[j], xf[i], acc[j][i]);
    }
  }
  for (int i = 0; i < TM; ++i) { const int m = m0 + (wm * TM + i) * 16 + col; if (m >= a.M) continue; const float xsv = a.xs[m];
    for (int j = 0; j < TN; ++j) { const int nb = n0 + (wn * TN + j) * 16 + half * 8; if (nb >= a.N) continue;
      const v8f wsv = *(const v8f*)(a.ws + nb); v8bf r; for (int e = 0; e < 8; ++e) r[e] = (__bf16)((float)acc[j][i][e] * xsv * wsv[e]);
      *(v8bf*)(a.c + (long)m * a.ldc + nb) = r; } }
}
template <int TM, int TN, int WM, int WN, int I4 = 0>
static void launch_gemm(const GemmArgs& a) { typedef Cfg<TM, TN, WM, WN, I4> C; gemm_i8_t<TM, TN, WM, WN, I4><<<dim3((a.M + C::BMR - 1) / C::BMR, (a.N + C::BNR - 1) / C::BNR), C::NTH>>>(a); }

// v2: all fragment loads of a K-block issued before its WMMAs (LDS latency overlaps the matrix ops); DB = 1 adds a second LDS
// buffer so the next tile is stored while this one computes: one barrier per K-block instead of two.
template <int TM, int TN, int WM, int WN, int DB, int I4 = 0>
__global__ void gemm_i8_v2(GemmArgs a) {
  typedef Cfg<TM, TN, WM, WN, I4> C; constexpr int KB = C::KB, NS = KB / 16, NB = DB ? 2 : 1;
  __shared__ __attribute__((aligned(16))) int8_t Xs[NB][C::BMR][KB + 8];
  __shared__ __attribute__((aligned(16))) int8_t Ws[NB][C::BNR][KB + 8];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM;
  const int m0 = blockIdx.x * C::BMR, n0 = blockIdx.y * C::BNR;
  v4i px[C::CX], pw[C::CW];
  auto load = [&](int k0) {
    for (int j = 0; j < C::CX; ++j) { const int c = tid + j * C::NTH, r = c / 4; px[j] = (m0 + r < a.M) ? *(const v4i*)(a.x + (long)(m0 + r) * a.K + k0 + (c % 4) * 16) : v4i{0, 0, 0, 0}; }
    for (int j = 0; j < C::CW; ++j) { const int c = tid + j * C::NTH, r = c / 4; pw[j] = (n0 + r < a.N) ? *(const v4i*)(a.w + (long)(n0 + r) * a.K + k0 + (c % 4) * 16) : v4i{0, 0, 0, 0}; } };
  auto store = [&](int b) {
    for (int j = 0; j < C::CX; ++j) { const int c = tid + j * C::NTH; *(v4i*)&Xs[b][c / 4][(c % 4) * 16] = px[j]; }
    for (int j = 0; j < C::CW; ++j) { const int c = tid + j * C::NTH; *(v4i*)&Ws[b][c / 4][(c % 4) * 16] = pw[j]; } };
  v8i acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8i{};
  load(0);
  if (DB) { store(0); if (a.K > KB) load(KB); }
  for (int k0 = 0, t = 0; k0 < a.K; k0 += KB, ++t) {
    const int b = DB ? (t & 1) : 0;
    lds_barrier();
    if (!DB) { store(0); lds_barrier(); if (k0 + KB < a.K) load(k0 + KB); }
    v2i xf[NS][TM], wf[NS][TN];
    for (int ks = 0; ks < NS; ++ks) { for (int i = 0; i < TM; ++i) xf[ks][i] = *(const v2i*)&Xs[b][(wm * TM + i) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) wf[ks][j] = *(const v2i*)&Ws[b][(wn * TN + j) * 16 + col][ks * 16 + half * 8]; }
    if (DB && k0 + KB < a.K) { store(b ^ 1); if (k0 + 2 * KB < a.K) load(k0 + 2 * KB); }
    for (int ks = 0; ks < NS; ++ks) for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i)
      acc[j][i] = I4 ? __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, wf[ks][j], true, xf[ks][i], acc[j][i], false) : wmma_iu8(wf[ks][j], xf[ks][i], acc[j][i]);
  }
  for (int i = 0; i < TM; ++i) { const int m = m0 + (wm * TM + i) * 16 + col; if (m >= a.M) continue; const float xsv = a.xs[m];
    for (int j = 0; j < TN; ++j) { const int nb = n0 + (wn * TN + j) * 16 + half * 8; if (nb >= a.N) continue;
      const v8f wsv = *(const v8f*)(a.ws + nb); v8bf r; for (int e = 0; e < 8; ++e) r[e] = (__bf16)((float)acc[j][i][e] * xsv * wsv[e]);
      *(v8bf*)(a.c + (long)m * a.ldc + nb) = r; } }
}
template <int TM, int TN, int WM, int WN, int DB, int I4 = 0>
static void launch_gemm_v2(const GemmArgs& a) { typedef Cfg<TM, TN, WM, WN, I4> C; gemm_i8_v2<TM, TN, WM, WN, DB, I4><<<dim3((a.M + C::BMR - 1) / C::BMR, (a.N + C::BNR - 1) / C::BNR), C::NTH>>>(a); }

// v3: TILED operands. x is [ceil(M/BMR)][K/64][BMR][64] (written directly by rotq8 with bmr = BMR), w is [ceil(N/BNR)][K/64][BNR][64]
// (permuted once at load); both zero-padded to whole tiles. A K-block's operands are then two contiguous BMR*64 / BNR*64 byte runs
// (every fetched cache line fully used) instead of BMR + BNR strided row segments.
// ACC = 1: add to the existing bf16 output. SG = 1: outputs are interleaved (gate, linear) pairs -> SwiGLU7 -> c [M][N/2].
// GS = 1: a.xs is [M][K/256] (one activation scale per row and 256-group). The int32 accumulators keep running over all of K
// (exact prefix sums A_g); after each group fp32 accumulators take A_g * (s_g - s_{g+1}), which sums to sum_g s_g * (A_g - A_{g-1})
// (summation by parts: no second int32 set, no reset). Needs a tile of at most 8 accumulators (int32 + fp32 sets in 256 VGPRs).
template <int TM, int TN, int WM, int WN, int DB, int I4 = 0, int SW = 0, int ACC = 0, int GS = 0, int SG = 0>
__global__ void gemm_i8_v3(GemmArgs a) {
  typedef Cfg<TM, TN, WM, WN, I4> C; constexpr int KB = C::KB, NS = KB / 16, NB = DB ? 2 : 1;
  __shared__ __attribute__((aligned(16))) int8_t Xs[NB][C::BMR][KB + 8];
  __shared__ __attribute__((aligned(16))) int8_t Ws[NB][C::BNR][KB + 8];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM;
  const int bm = SW ? blockIdx.y : blockIdx.x, bn = SW ? blockIdx.x : blockIdx.y; const int m0 = bm * C::BMR, n0 = bn * C::BNR, nkb = a.K / KB;
  const int8_t* xt = a.x + (long)bm * nkb * (C::BMR * KB) + tid * 16; const int8_t* wt = a.w + (long)bn * nkb * (C::BNR * KB) + tid * 16;
  v4i px[C::CX], pw[C::CW];
  auto load = [&](int kb) { for (int j = 0; j < C::CX; ++j) px[j] = *(const v4i*)(xt + (long)kb * (C::BMR * KB) + j * C::NTH * 16); for (int j = 0; j < C::CW; ++j) pw[j] = *(const v4i*)(wt + (long)kb * (C::BNR * KB) + j * C::NTH * 16); };
  auto store = [&](int b) {
    for (int j = 0; j < C::CX; ++j) { const int c = tid + j * C::NTH; *(v4i*)&Xs[b][c / 4][(c % 4) * 16] = px[j]; }
    for (int j = 0; j < C::CW; ++j) { const int c = tid + j * C::NTH; *(v4i*)&Ws[b][c / 4][(c % 4) * 16] = pw[j]; } };
  v8i acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8i{};
  v8f facc[GS ? TN : 1][GS ? TM : 1]; float gsc[TM]; const int G = a.K / 256;
  if (GS) for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) facc[j][i] = v8f{};
  load(0);
  if (DB) { store(0); if (nkb > 1) load(1); }
  for (int t = 0; t < nkb; ++t) {
    const int b = DB ? (t & 1) : 0;
    if (GS && (t & 3) == 0) for (int i = 0; i < TM; ++i) { const int m = m0 + (wm * TM + i) * 16 + col, gi = t / 4; gsc[i] = m < a.M ? a.xs[(long)m * G + gi] - (gi + 1 < G ? a.xs[(long)m * G + gi + 1] : 0.0f) : 0.0f; }
    lds_barrier();
    if (!DB) { store(0); lds_barrier(); if (t + 1 < nkb) load(t + 1); }
    v2i xf[NS][TM], wf[NS][TN];
    for (int ks = 0; ks < NS; ++ks) { for (int i = 0; i < TM; ++i) xf[ks][i] = *(const v2i*)&Xs[b][(wm * TM + i) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) wf[ks][j] = *(const v2i*)&Ws[b][(wn * TN + j) * 16 + col][ks * 16 + half * 8]; }
    if (DB && t + 1 < nkb) { store(b ^ 1); if (t + 2 < nkb) load(t + 2); }
    for (int ks = 0; ks < NS; ++ks) for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i)
      acc[j][i] = I4 ? __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, wf[ks][j], true, xf[ks][i], acc[j][i], false) : wmma_iu8(wf[ks][j], xf[ks][i], acc[j][i]);
    if (GS && (t & 3) == 3) for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) facc[j][i] += __builtin_convertvector(acc[j][i], v8f) * gsc[i];
  }
  for (int i = 0; i < TM; ++i) { const int m = m0 + (wm * TM + i) * 16 + col; if (m >= a.M) continue; const float xsv = GS ? 1.0f : a.xs[m];
    for (int j = 0; j < TN; ++j) { const int nb = n0 + (wn * TN + j) * 16 + half * 8; if (nb >= a.N) continue;
      const v8f wsv = *(const v8f*)(a.ws + nb); v8f val; for (int e = 0; e < 8; ++e) val[e] = (GS ? facc[j][i][e] : (float)acc[j][i][e] * xsv) * wsv[e];
      if (SG) { __bf16* cp = a.c + (long)m * a.ldc + nb / 2; v4bf r; for (int e = 0; e < 4; ++e) r[e] = (__bf16)swiglu7(val[2 * e], val[2 * e + 1]);
        if (ACC) { const v4bf old = *(const v4bf*)cp; for (int e = 0; e < 4; ++e) r[e] = (__bf16)((float)old[e] + (float)r[e]); } *(v4bf*)cp = r; }
      else { __bf16* cp = a.c + (long)m * a.ldc + nb; v8bf r;
        if (ACC) { const v8bf old = *(const v8bf*)cp; for (int e = 0; e < 8; ++e) val[e] += (float)old[e]; } r = f2bf(val);
        *(v8bf*)cp = r; } } }
}
template <int TM, int TN, int WM, int WN, int DB, int I4 = 0, int SW = 0, int ACC = 0, int GS = 0, int SG = 0>
static void launch_gemm_v3(const GemmArgs& a) { typedef Cfg<TM, TN, WM, WN, I4> C; const int gm = (a.M + C::BMR - 1) / C::BMR, gn = (a.N + C::BNR - 1) / C::BNR; gemm_i8_v3<TM, TN, WM, WN, DB, I4, SW, ACC, GS, SG><<<SW ? dim3(gn, gm) : dim3(gm, gn), C::NTH>>>(a); }
}  // namespace g8
