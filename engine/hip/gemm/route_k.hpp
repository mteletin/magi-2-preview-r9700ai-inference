// MAGI-2 MoE routing on gfx1201, per head: sigmoid router scores, top-k on (score + bias), probabilities, and the grouping of routed
// rows by expert into padded tiles for the fused expert kernel. No host round trip: the expert kernel is launched on an upper-bound
// grid and unused tiles exit immediately.
//   router_scores  x [T][256] bf16  x  Wr [256][256] fp32  -> score [T][256] fp32 (sigmoid). The fp32 router weights are NOT bf16
//                  values, so they are split into hi + mid + lo bf16 parts (exact to fp32) and accumulated in one fp32 accumulator;
//                  bf16 x bf16 products are exact in fp32, so this matches an fp32 GEMM up to summation order.
//   topk           one wave per (token): key = score + bias, 6 x (lane-local max, cross-lane reduce, mask); prob = score / sum * scale;
//                  histogram of experts by atomics.
//   prefix         tiles per expert, tile table, row bases (one small workgroup)
//   place          slot = base[e] + atomic(fill[e]); gather / prob / inverse tables
#pragma once
#include "gemm_i8_k.hpp"
namespace rt {
using g8::lds_barrier; using g8::wmma_bf16;
constexpr int E = 256, DH = 256, TM = 2, TN = 4, WM = 4, WN = 4, BMR = WM * TM * 16 /*128*/, BNR = WN * TN * 16 /*256*/, KE = 64 /*elements per K-block*/, NTH = WM * WN * 32 /*512*/;
constexpr int CX = BMR * (KE * 2 / 16) / NTH /*2*/, CW = BNR * (KE * 2 / 16) / NTH /*4*/, NPART = 3;
// wr: [NPART][DH/KE][BNR][KE] bf16 (hi, mid, lo parts of the fp32 router matrix, K natural order)
__global__ __launch_bounds__(NTH) void router_scores(const __bf16* x, long ldx, const __bf16* wr, float* score, int T) {
  __shared__ __attribute__((aligned(16))) __bf16 Xs[BMR][KE + 4];
  __shared__ __attribute__((aligned(16))) __bf16 Ws[BNR][KE + 4];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM, m0 = blockIdx.x * BMR;
  v8bf px[CX], pw[CW];
  auto load = [&](int p, int kb) {
    for (int j = 0; j < CX; ++j) { const int c = tid + j * NTH, r = c / 8; if (m0 + r < T) px[j] = *(const v8bf*)(x + (long)(m0 + r) * ldx + kb * KE + (c % 8) * 8); else for (int i = 0; i < 8; ++i) px[j][i] = (__bf16)0.0f; }
    for (int j = 0; j < CW; ++j) pw[j] = *(const v8bf*)(wr + ((long)(p * (DH / KE) + kb) * BNR) * KE + (long)(tid + j * NTH) * 8); };
  v8f acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8f{};
  load(0, 0);
  for (int t = 0; t < NPART * (DH / KE); ++t) {
    lds_barrier();
    for (int j = 0; j < CX; ++j) { const int c = tid + j * NTH; *(v8bf*)&Xs[c / 8][(c % 8) * 8] = px[j]; }
    for (int j = 0; j < CW; ++j) { const int c = tid + j * NTH; *(v8bf*)&Ws[c / 8][(c % 8) * 8] = pw[j]; }
    lds_barrier();
    if (t + 1 < NPART * (DH / KE)) load((t + 1) / (DH / KE), (t + 1) % (DH / KE));
    for (int ks = 0; ks < KE / 16; ++ks) { v8bf xf[TM], wf[TN];
      for (int i = 0; i < TM; ++i) xf[i] = *(const v8bf*)&Xs[(wm * TM + i) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) wf[j] = *(const v8bf*)&Ws[(wn * TN + j) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = wmma_bf16(wf[j], xf[i], acc[j][i]); }
  }
  for (int i = 0; i < TM; ++i) { const int m = m0 + (wm * TM + i) * 16 + col; if (m >= T) continue;
    for (int j = 0; j < TN; ++j) { v8f s; for (int e = 0; e < 8; ++e) s[e] = 1.0f / (1.0f + __expf(-acc[j][i][e])); *(v8f*)(score + (long)m * E + (wn * TN + j) * 16 + half * 8) = s; } }
}
// sel [T][K], prob [T][K], cnt [E] (must be zero on entry). 8 rows per 256-thread workgroup, one wave per row.
template <int K>
__global__ void topk(const float* score, const float* bias, int* sel, float* prob, unsigned* cnt, int T, float route_scale) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; if (row >= T) return;
  const float* sr = score + (long)row * E; v8f key = *(const v8f*)(sr + l * 8); const v8f b = *(const v8f*)(bias + l * 8); for (int x = 0; x < 8; ++x) key[x] += b[x];
  int si[K]; float sv[K], sum = 0.0f;
  for (int t = 0; t < K; ++t) { float bv = key[0]; int bi = l * 8;
    for (int x = 1; x < 8; ++x) if (key[x] > bv) { bv = key[x]; bi = l * 8 + x; }
    for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor(bv, o, 32); const int oi = __shfl_xor(bi, o, 32); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
    if (bi / 8 == l) key[bi % 8] = -INFINITY;
    si[t] = bi; sv[t] = sr[bi]; sum += sv[t]; }
  const float inv = route_scale / fmaxf(sum, 1e-12f);
  if (l < K) { sel[(long)row * K + l] = si[l]; prob[(long)row * K + l] = sv[l] * inv; atomicAdd(&cnt[si[l]], 1u); }
}
// one workgroup of E threads: tiles per expert (rows_per_tile), bases, tile table; fill counters reset. tile_exp must be pre-set to -1.
__global__ void route_prefix(const unsigned* cnt, int* ebase, unsigned* fill, int* tile_exp, int* ntiles, int rows_per_tile) {
  const int e = threadIdx.x; int base = 0; for (int i = 0; i < e; ++i) base += (cnt[i] + rows_per_tile - 1) / rows_per_tile;
  const int nt = (cnt[e] + rows_per_tile - 1) / rows_per_tile; ebase[e] = base * rows_per_tile; fill[e] = 0; for (int i = 0; i < nt; ++i) tile_exp[base + i] = e;
  if (e == E - 1) ntiles[0] = base + nt;
}
// gather must be pre-set to -1 over the padded row space
template <int K>
__global__ void route_place(const int* sel, const float* prob, const int* ebase, unsigned* fill, int* gather, float* prob_p, int* inv, int T) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long)T * K) return;
  const int e = sel[i]; const int slot = ebase[e] + (int)atomicAdd(&fill[e], 1u); gather[slot] = (int)(i / K); prob_p[slot] = prob[i]; inv[i] = slot;
}
}  // namespace rt
