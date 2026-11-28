// MAGI-2 routed experts, W8A8 on gfx1201: grouped GEMMs built on the g8 primitives.
//
// One MoE head: every token's 256-wide slice goes through top_k of that head's experts. Routed rows are grouped by expert and
// padded per expert to whole 128-row tiles ("padded row space"), so every workgroup works on (one expert, one 128-row tile).
//   prep    g8::rotq8<1>   x slice [T][256] bf16  -> xq [T][256] int8 (rotated, per-row scale sx)          (once per token)
//   moe_gu  grouped GEMM   xq (gathered through gather[row]) x Wgu_e -> gate, up; SwiGLU7 in the epilogue  -> hid [Rp][1280] bf16
//   rotq    g8::rotq8<8>   hid -> hq [Rp/128][20][128][64] int8 (rotated per 256-group), sh [Rp]
//   moe_dn  grouped GEMM   hq x Wd_e -> y [Rp][256] bf16, scaled by sh * sd * route probability
//   scatter               out[t] = sum of the token's top_k rows of y
// Weight layouts (built once at load): Wgu_e = gate/up interleaved in 16-row tiles (so a wave's accumulator pair holds gate and up
// of the same outputs), tiled [10][4][256][64]; Wd_e tiled [20][256][64]; K transposed inside each 256-group as rotq8 writes it.
#pragma once
#include "gemm_i8_k.hpp"
namespace moe8 {
using g8::lds_barrier; using g8::wmma_iu8;
constexpr int TM = 4, TN = 4, WM = 2, WN = 4, BMR = WM * TM * 16 /*128 rows*/, BNR = WN * TN * 16 /*256*/, KB = 64, NTH = WM * WN * 32 /*256*/, CX = BMR * 4 / NTH /*2*/, CW = BNR * 4 / NTH /*4*/;
constexpr int DH = 256, DE = 1280, GU_BLOCKS = 2 * DE / BNR /*10*/, GU_KB = DH / KB /*4*/, DN_KB = DE / KB /*20*/;

using g8::swiglu7;

struct GuArgs { const int8_t* xq; const int* gather; const int8_t* wgu; const float* sx; const float* sg; const float* su; const int* tile_exp; __bf16* hid; int tau0; };
// grid (GU_BLOCKS, tiles): N-block fastest so the 10 workgroups of a tile share its X rows
__global__ __launch_bounds__(NTH) void moe_gu(GuArgs a) {
  __shared__ __attribute__((aligned(16))) int8_t Xs[BMR][KB + 8];
  __shared__ __attribute__((aligned(16))) int8_t Ws[BNR][KB + 8];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM;
  const int nb = blockIdx.x, tau = a.tau0 + blockIdx.y, e = a.tile_exp[tau]; const long rb = (long)tau * BMR;
  long xoff[CX]; bool xv[CX];
  for (int j = 0; j < CX; ++j) { const int c = tid + j * NTH, g = a.gather[rb + c / 4]; xv[j] = g >= 0; xoff[j] = (long)g * DH + (c % 4) * 16; }
  const int8_t* wt = a.wgu + ((long)e * GU_BLOCKS + nb) * GU_KB * (BNR * KB) + tid * 16;
  v4i px[CX], pw[CW];
  auto load = [&](int kb) { for (int j = 0; j < CX; ++j) px[j] = xv[j] ? *(const v4i*)(a.xq + xoff[j] + kb * KB) : v4i{0, 0, 0, 0}; for (int j = 0; j < CW; ++j) pw[j] = *(const v4i*)(wt + (long)kb * (BNR * KB) + j * NTH * 16); };
  v8i acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8i{};
  load(0);
  for (int t = 0; t < GU_KB; ++t) {
    lds_barrier();
    for (int j = 0; j < CX; ++j) { const int c = tid + j * NTH; *(v4i*)&Xs[c / 4][(c % 4) * 16] = px[j]; }
    for (int j = 0; j < CW; ++j) { const int c = tid + j * NTH; *(v4i*)&Ws[c / 4][(c % 4) * 16] = pw[j]; }
    lds_barrier();
    if (t + 1 < GU_KB) load(t + 1);
    for (int ks = 0; ks < KB / 16; ++ks) { v2i xf[TM], wf[TN];
      for (int i = 0; i < TM; ++i) xf[i] = *(const v2i*)&Xs[(wm * TM + i) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) wf[j] = *(const v2i*)&Ws[(wn * TN + j) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = wmma_iu8(wf[j], xf[i], acc[j][i]); }
  }
  for (int i = 0; i < TM; ++i) { const int ml = (wm * TM + i) * 16 + col, g = a.gather[rb + ml]; const float xsv = g >= 0 ? a.sx[g] : 0.0f;
    for (int jp = 0; jp < TN / 2; ++jp) { const int n0 = (nb * (BNR / 32) + wn * (TN / 2) + jp) * 16 + half * 8;
      const v8f sgv = *(const v8f*)(a.sg + (long)e * DE + n0), suv = *(const v8f*)(a.su + (long)e * DE + n0); v8bf r;
      for (int x = 0; x < 8; ++x) r[x] = (__bf16)swiglu7((float)acc[2 * jp][i][x] * (xsv * sgv[x]), (float)acc[2 * jp + 1][i][x] * (xsv * suv[x]));
      *(v8bf*)(a.hid + (rb + ml) * DE + n0) = r; } }
}

struct DnArgs { const int8_t* hq; const int8_t* wd; const float* sh; const float* sd; const float* prob; const int* tile_exp; __bf16* y; int tau0; };
// grid (tiles): hq tile tau (128 rows x 1280) against the expert's whole down matrix (256 x 1280)
__global__ __launch_bounds__(NTH) void moe_dn(DnArgs a) {
  __shared__ __attribute__((aligned(16))) int8_t Xs[BMR][KB + 8];
  __shared__ __attribute__((aligned(16))) int8_t Ws[BNR][KB + 8];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM;
  const int tau = a.tau0 + blockIdx.x, e = a.tile_exp[tau]; const long rb = (long)tau * BMR;
  const int8_t* xt = a.hq + (long)tau * DN_KB * (BMR * KB) + tid * 16; const int8_t* wt = a.wd + (long)e * DN_KB * (BNR * KB) + tid * 16;
  v4i px[CX], pw[CW];
  auto load = [&](int kb) { for (int j = 0; j < CX; ++j) px[j] = *(const v4i*)(xt + (long)kb * (BMR * KB) + j * NTH * 16); for (int j = 0; j < CW; ++j) pw[j] = *(const v4i*)(wt + (long)kb * (BNR * KB) + j * NTH * 16); };
  v8i acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8i{};
  load(0);
  for (int t = 0; t < DN_KB; ++t) {
    lds_barrier();
    for (int j = 0; j < CX; ++j) { const int c = tid + j * NTH; *(v4i*)&Xs[c / 4][(c % 4) * 16] = px[j]; }
    for (int j = 0; j < CW; ++j) { const int c = tid + j * NTH; *(v4i*)&Ws[c / 4][(c % 4) * 16] = pw[j]; }
    lds_barrier();
    if (t + 1 < DN_KB) load(t + 1);
    for (int ks = 0; ks < KB / 16; ++ks) { v2i xf[TM], wf[TN];
      for (int i = 0; i < TM; ++i) xf[i] = *(const v2i*)&Xs[(wm * TM + i) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) wf[j] = *(const v2i*)&Ws[(wn * TN + j) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = wmma_iu8(wf[j], xf[i], acc[j][i]); }
  }
  for (int i = 0; i < TM; ++i) { const long r = rb + (wm * TM + i) * 16 + col; const float xsv = a.sh[r] * a.prob[r];
    for (int j = 0; j < TN; ++j) { const int n0 = (wn * TN + j) * 16 + half * 8; const v8f sdv = *(const v8f*)(a.sd + (long)e * DH + n0); v8bf o;
      for (int x = 0; x < 8; ++x) o[x] = (__bf16)((float)acc[j][i][x] * xsv * sdv[x]);
      *(v8bf*)(a.y + r * DH + n0) = o; } }
}

// out[t][0..256) = sum over the token's top_k routed rows; one wave per token (8 values per lane)
__global__ void moe_scatter(const __bf16* y, const int* inv, __bf16* out, int T, int topk, long ldo) {
  const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; if (t >= T) return;
  v8f s = {}; for (int k = 0; k < topk; ++k) { const v8bf v = *(const v8bf*)(y + (long)inv[(long)t * topk + k] * DH + l * 8); for (int x = 0; x < 8; ++x) s[x] += (float)v[x]; }
  v8bf o; for (int x = 0; x < 8; ++x) o[x] = (__bf16)s[x]; *(v8bf*)(out + (long)t * ldo + l * 8) = o;
}
}  // namespace moe8

// ---------------------------------------------------------------------------------------------------------------------------
// Fused routed-expert kernel: one workgroup = (expert, 64-row tile), everything on-chip.
//   for each 256-wide group g of the hidden layer (5 groups):
//     2 x [gate/up GEMM over K=256 (4 K-blocks) -> SwiGLU7 epilogue -> hid as f16 into LDS]        (128 hidden outputs per pass)
//     rotate each (row, group) with two f16 WMMAs (H16.G.H16), quantise to INT8 with a per-(row, group) scale, in place in LDS
//     down GEMM over that group's K=256 straight from LDS codes; int32 partial -> fp32 accumulator (x group scale)
//   y = accumulator x sd x route probability.
// No hid / hq intermediates in global memory (v1 moved ~2.8 GB per head through DRAM). Numerics differ from v1 in two documented
// ways: the hidden activations get one scale per (row, 256-group) instead of per row (finer), and hid is rounded to f16 (10-bit
// mantissa) instead of bf16 before the rotation.
namespace moe8f {
using g8::lds_barrier; using g8::wmma_iu8; using g8::h16; using moe8::swiglu7;
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
constexpr int TM = 2, TN = 4, WM = 2, WN = 4, BMR = WM * TM * 16 /*64*/, BNR = WN * TN * 16 /*256*/, KB = 64, NTH = WM * WN * 32 /*256*/, CW = BNR * 4 / NTH /*4*/;
constexpr int DH = 256, DE = 1280, NG = DE / 256;
__device__ __forceinline__ v8f wmma_f16(v8h a, v8h b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
struct FArgs { const int8_t* xq; const int* gather; const int8_t* wgu; const int8_t* wd; const float* sx; const float* sg; const float* su; const float* sd; const float* prob; const int* tile_exp; __bf16* y; int tau0; };
__global__ __launch_bounds__(NTH) void moe_fused(FArgs a) {
  __shared__ __attribute__((aligned(16))) int8_t Xs[BMR][KB + 8];
  __shared__ __attribute__((aligned(16))) int8_t Ws[BNR][KB + 8];
  __shared__ __attribute__((aligned(16))) _Float16 Hd[BMR][256 + 4];   // f16 hid of the current group; the first 256 BYTES of a row are then reused for its INT8 codes
  __shared__ float Sc[BMR];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM;
  const int tau = a.tau0 + blockIdx.x, e = a.tile_exp[tau]; const long rb = (long)tau * BMR;
  if (e < 0) return;   // unused tile of an upper-bound grid (uniform for the whole workgroup)
  const int g0 = a.gather[rb + tid / 4]; const bool xv = g0 >= 0; const int8_t* xsrc = a.xq + (long)g0 * DH + (tid % 4) * 16;
  const int8_t* wgu = a.wgu + (long)e * (2 * NG * 4) * (BNR * KB) + tid * 16; const int8_t* wdn = a.wd + (long)e * (NG * 4) * (BNR * KB) + tid * 16;
  v4i px = {}, pw[CW];
  auto load_x = [&](int kb) { if (xv) px = *(const v4i*)(xsrc + kb * KB); };
  auto load_w = [&](const int8_t* base, int blk) { for (int j = 0; j < CW; ++j) pw[j] = *(const v4i*)(base + (long)blk * (BNR * KB) + j * NTH * 16); };
  auto store_x = [&]() { *(v4i*)&Xs[tid / 4][(tid % 4) * 16] = px; };
  auto store_w = [&]() { for (int j = 0; j < CW; ++j) { const int c = tid + j * NTH; *(v4i*)&Ws[c / 4][(c % 4) * 16] = pw[j]; } };
  int rowm[TM]; float xsv[TM];
  for (int i = 0; i < TM; ++i) { rowm[i] = (wm * TM + i) * 16 + col; const int gi = a.gather[rb + rowm[i]]; xsv[i] = gi >= 0 ? a.sx[gi] : 0.0f; }
  v8h hf; for (int x = 0; x < 8; ++x) hf[x] = (_Float16)h16(col, half * 8 + x);
  v8f yf[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) yf[j][i] = v8f{};
  load_x(0); load_w(wgu, 0);
  for (int g = 0; g < NG; ++g) {
    for (int sub = 0; sub < 2; ++sub) { const int nb = 2 * g + sub;
      v8i acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8i{};
      for (int kb = 0; kb < 4; ++kb) {
        lds_barrier(); store_x(); store_w(); lds_barrier();
        if (kb < 3) { load_x(kb + 1); load_w(wgu, nb * 4 + kb + 1); } else if (sub == 0) { load_x(0); load_w(wgu, (nb + 1) * 4); } else load_w(wdn, g * 4);
        _Pragma("clang loop unroll(disable)") for (int ks = 0; ks < KB / 16; ++ks) { v2i xf[TM], wf[TN];
          for (int i = 0; i < TM; ++i) xf[i] = *(const v2i*)&Xs[(wm * TM + i) * 16 + col][ks * 16 + half * 8];
          for (int j = 0; j < TN; ++j) wf[j] = *(const v2i*)&Ws[(wn * TN + j) * 16 + col][ks * 16 + half * 8];
          for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = wmma_iu8(wf[j], xf[i], acc[j][i]); } }
      for (int i = 0; i < TM; ++i) for (int jp = 0; jp < TN / 2; ++jp) { const int nl = (wn * (TN / 2) + jp) * 16 + half * 8, n = g * 256 + sub * 128 + nl;
        const v8f sgv = *(const v8f*)(a.sg + (long)e * DE + n), suv = *(const v8f*)(a.su + (long)e * DE + n); v8h r;
        for (int x = 0; x < 8; ++x) r[x] = (_Float16)swiglu7((float)acc[2 * jp][i][x] * (xsv[i] * sgv[x]), (float)acc[2 * jp + 1][i][x] * (xsv[i] * suv[x]));
        *(v8h*)&Hd[rowm[i]][sub * 128 + nl] = r; __builtin_amdgcn_sched_barrier(0); } }
    lds_barrier();
    for (int rr = 0; rr < BMR / (WM * WN); ++rr) { const int row = wave * (BMR / (WM * WN)) + rr;   // 8 rows per wave: one (row, group) = one 16x16 matrix
      const v8h gf = *(const v8h*)&Hd[row][16 * col + half * 8]; const v8f d1 = wmma_f16(gf, hf, v8f{}); v8h d1h; for (int x = 0; x < 8; ++x) d1h[x] = (_Float16)d1[x];
      const v8f r = wmma_f16(hf, d1h, v8f{}); float am = 0.0f; for (int x = 0; x < 8; ++x) am = fmaxf(am, fabsf(r[x]));
      for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
      const float s = fmaxf(am / 127.0f, 1e-30f), inv = 1.0f / s; unsigned lo = 0, hi = 0;
      // signed INT8 via the hardware u8 pack (round-to-nearest-even, saturating): u8(v + 128) ^ 0x80 == int8(round(v))
      for (int x = 0; x < 8; ++x) { const float v = fmaf(r[x], inv, 128.0f); if (x < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(v, x, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(v, x - 4, hi); }
      *(v2i*)((int8_t*)&Hd[row][0] + 16 * col + half * 8) = v2i{(int)(lo ^ 0x80808080u), (int)(hi ^ 0x80808080u)}; if (l == 0) Sc[row] = s; __builtin_amdgcn_sched_barrier(0); }
    { v8i acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8i{};
      for (int kb = 0; kb < 4; ++kb) {
        lds_barrier(); store_w(); lds_barrier();
        if (kb < 3) load_w(wdn, g * 4 + kb + 1); else if (g + 1 < NG) { load_x(0); load_w(wgu, 2 * (g + 1) * 4); }
        _Pragma("clang loop unroll(disable)") for (int ks = 0; ks < KB / 16; ++ks) { v2i xf[TM], wf[TN];
          for (int i = 0; i < TM; ++i) xf[i] = *(const v2i*)((const int8_t*)&Hd[(wm * TM + i) * 16 + col][0] + kb * KB + ks * 16 + half * 8);
          for (int j = 0; j < TN; ++j) wf[j] = *(const v2i*)&Ws[(wn * TN + j) * 16 + col][ks * 16 + half * 8];
          for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = wmma_iu8(wf[j], xf[i], acc[j][i]); } }
      for (int i = 0; i < TM; ++i) { const float sc = Sc[rowm[i]]; for (int j = 0; j < TN; ++j) for (int x = 0; x < 8; ++x) yf[j][i][x] += (float)acc[j][i][x] * sc; } }
  }
  for (int i = 0; i < TM; ++i) { const long r = rb + rowm[i]; const float pr = a.prob[r];
    for (int j = 0; j < TN; ++j) { const int n0 = (wn * TN + j) * 16 + half * 8; const v8f sdv = *(const v8f*)(a.sd + (long)e * DH + n0); v8bf o;
      for (int x = 0; x < 8; ++x) o[x] = (__bf16)(yf[j][i][x] * pr * sdv[x]);
      *(v8bf*)(a.y + r * DH + n0) = o; } }
}
}  // namespace moe8f
