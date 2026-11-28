// MAGI-2 attention, 4-bit scores tier for gfx1201: INT4 Q*K^T (v_wmma_i32_16x16x32_iu4) + u8 P x INT8 V (as aq8 v5).
// Accuracy aids (SageAttention2-style, adapted to the sink):
//   s_ij = (q_i - qbar).(k_j - kbar) + q_i.kbar + qbar.(k_j - kbar)
//        =  INT4 product               + c_i      + b_j
//   c_i is constant per query: softmax-invariant except against the sink, so the sink logit becomes sink - c_i (per query);
//   b_j is a per-key bias computed in fp32 and added to the scores. Optional Hadamard-128 rotation of both (dot-preserving)
//   flattens the per-row range before the 15-level quantiser. Q scale per query (lane-local), K scale per key.
// B = 1 only (experiment tier). Layout probe for iu4 included.
#pragma once
#include "attn_q8_k.hpp"
namespace aq4 {
using aq8::BM; using aq8::BN; using aq8::D; using aq8::NT; using aq8::fwht128;
__device__ __forceinline__ v8i wmma_iu4(v2i a, v2i b, v8i c) { return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, c, false); }

// A [16][32], B [32][16] signed 4-bit values in int8; D [16][16] int32. Hypothesis: lane l -> row/col l%16, k = (l/16)*16 + nibble index.
__global__ void iu4_probe(const int8_t* A, const int8_t* B, int* Dm) {
  const int l = threadIdx.x; unsigned long long a = 0, b = 0;
  for (int i = 0; i < 16; ++i) { a |= (unsigned long long)(A[(l % 16) * 32 + (l / 16) * 16 + i] & 0xF) << (4 * i); b |= (unsigned long long)(B[((l / 16) * 16 + i) * 16 + (l % 16)] & 0xF) << (4 * i); }
  v2i av = {(int)(a & 0xFFFFFFFFull), (int)(a >> 32)}, bv = {(int)(b & 0xFFFFFFFFull), (int)(b >> 32)}; v8i c = {};
  c = wmma_iu4(av, bv, c);
  for (int i = 0; i < 8; ++i) Dm[((l / 16) * 8 + i) * 16 + (l % 16)] = c[i];
}

__device__ __forceinline__ unsigned pack4(const float v[4], float inv) { unsigned code = 0; for (int i = 0; i < 4; ++i) { const int c = (int)fmaxf(-7.f, fminf(7.f, rintf(v[i] * inv))); code |= (unsigned)(c & 0xF) << (4 * i); } return code; }
constexpr float LOG2E = 1.4426950408889634f;
// q [t][h][d] bf16 -> q4 [h][t][64 bytes], sq [h][t] (absmax/7 of the centred, optionally rotated row), sinkq [h][t] = (sink - scale*q.kbar)*log2e
__global__ void quant_q4(const __bf16* q, const float* qbar, const float* kbar, const float* sink, uint8_t* q4, float* sq, float* sinkq, int S, int H, long tstride, float scale, int rot) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32, h = blockIdx.y; if (row >= S) return;
  const __bf16* p = q + (long)row * tstride + h * D + l * 4; float v[4], dot = 0;
  for (int i = 0; i < 4; ++i) { const float x = (float)p[i]; dot += x * kbar[h * D + l * 4 + i]; v[i] = x - qbar[h * D + l * 4 + i]; }
  if (rot) fwht128(v, l);
  float am = 0; for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(v[i]));
  for (int o = 16; o; o >>= 1) { am = fmaxf(am, __shfl_xor(am, o, 32)); dot += __shfl_xor(dot, o, 32); }
  const float s = fmaxf(am / 7.0f, 1e-30f);
  *(uint16_t*)(q4 + ((long)h * S + row) * 64 + l * 2) = (uint16_t)pack4(v, 1.0f / s);
  if (l == 0) { sq[(long)h * S + row] = s; sinkq[(long)h * S + row] = (sink[h] - scale * dot) * LOG2E; }
}
// k -> k4 [h][Spad][64], ksc [h][Spad] per-key scale, kb [h][Spad] = scale*log2e * qbar.(k - kbar); padding keys: scale 0, bias -1e30
__global__ void quant_k4(const __bf16* k, const float* qbar, const float* kbar, uint8_t* k4, float* ksc, float* kb, int S, int Spad, int H, long tstride, float scale, int rot) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32, h = blockIdx.y; if (row >= Spad) return;
  uint16_t* dst = (uint16_t*)(k4 + ((long)h * Spad + row) * 64 + l * 2);
  if (row >= S) { *dst = 0; if (l == 0) { ksc[(long)h * Spad + row] = 0.0f; kb[(long)h * Spad + row] = -1e30f; } return; }
  const __bf16* p = k + (long)row * tstride + h * D + l * 4; float v[4], dot = 0;
  for (int i = 0; i < 4; ++i) { v[i] = (float)p[i] - kbar[h * D + l * 4 + i]; dot += v[i] * qbar[h * D + l * 4 + i]; }
  if (rot) fwht128(v, l);
  float am = 0; for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(v[i]));
  for (int o = 16; o; o >>= 1) { am = fmaxf(am, __shfl_xor(am, o, 32)); dot += __shfl_xor(dot, o, 32); }
  const float s = fmaxf(am / 7.0f, 1e-30f); *dst = (uint16_t)pack4(v, 1.0f / s);
  if (l == 0) { ksc[(long)h * Spad + row] = s; kb[(long)h * Spad + row] = scale * dot * LOG2E; }
}

struct Args6 { const uint8_t *q4, *k4; const float *sq, *sinkq, *ksc, *kb; const int8_t* vt8; const unsigned* vmax; const float* sink; __bf16* o; float* lse; int S, Spad, H; long otstride; float scale; };
__global__ __launch_bounds__(NT) void attn_fwd_q4(Args6 a) {
  __shared__ __attribute__((aligned(16))) uint8_t Ks[BN][64 + 8];
  __shared__ __attribute__((aligned(16))) int8_t Vs[D][BN + 8];
  __shared__ __attribute__((aligned(32))) float kss[BN];
  __shared__ __attribute__((aligned(32))) float kbs[BN];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int h = blockIdx.y, qi = blockIdx.x * BM + wave * 16 + col; const float U8OFF = 7.99435343685886f;
  const uint8_t* kb4 = a.k4 + (long)h * a.Spad * 64; const int8_t* vb = a.vt8 + (long)h * D * a.Spad; const float* kscb = a.ksc + (long)h * a.Spad; const float* kbb = a.kb + (long)h * a.Spad;
  v2i qf[4]; const float qs = (qi < a.S ? a.sq[(long)h * a.S + qi] : 0.0f) * a.scale * LOG2E;
  for (int ks = 0; ks < 4; ++ks) { if (qi < a.S) qf[ks] = *(const v2i*)(a.q4 + ((long)h * a.S + qi) * 64 + ks * 16 + half * 8); else qf[ks] = v2i{0, 0}; }
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  const float sink0 = qi < a.S ? a.sinkq[(long)h * a.S + qi] : 0.0f; float m_run = sink0, d_run = 1.0f;
  constexpr int BIAS_BITS = 0x4B400000; constexpr float BIAS_F = 12582912.0f; float o_bias = 0.0f; int it = 0;
  v2i pk[2], pv[4]; float pks = 0.0f, pkb = 0.0f;
  auto load = [&](int k0) { for (int j = 0; j < 2; ++j) { const int c = tid + j * NT; pk[j] = *(const v2i*)(kb4 + (long)(k0 + c / 8) * 64 + (c % 8) * 8); }
    for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; pv[j] = *(const v2i*)(vb + (long)(c / 8) * a.Spad + k0 + (c % 8) * 8); }
    if (tid < BN) { pks = kscb[k0 + tid]; pkb = kbb[k0 + tid]; } };
  auto store = [&]() { for (int j = 0; j < 2; ++j) { const int c = tid + j * NT; *(v2i*)&Ks[c / 8][(c % 8) * 8] = pk[j]; } for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; *(v2i*)&Vs[c / 8][(c % 8) * 8] = pv[j]; }
    if (tid < BN) { kss[tid] = pks; kbs[tid] = pkb; } };
  load(0);
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    __syncthreads(); store(); __syncthreads();
    if (k0 + BN < a.S) load(k0 + BN);
    float s[4][8], tile_m = -INFINITY;
    for (int kt = 0; kt < 4; ++kt) { v8i st = {}; for (int ks = 0; ks < 4; ++ks) st = wmma_iu4(*(const v2i*)&Ks[kt * 16 + col][ks * 16 + half * 8], qf[ks], st);
      const v8f ksv = *(const v8f*)&kss[kt * 16 + half * 8], kbv = *(const v8f*)&kbs[kt * 16 + half * 8];
      for (int i = 0; i < 8; ++i) { s[kt][i] = fmaf((float)st[i] * qs, ksv[i], kbv[i]); tile_m = fmaxf(tile_m, s[kt][i]); } }
    tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 16, 32)) - U8OFF;
    const bool upd = tile_m > m_run; const float next_m = upd ? tile_m + 8.0f : m_run;
    if (__any(upd)) { const float os = __builtin_amdgcn_exp2f(m_run - next_m); d_run *= os; o_bias *= os; for (int t = 0; t < 8; ++t) o[t] *= os; }
    const float tscale = __builtin_amdgcn_exp2f(tile_m - next_m); m_run = next_m;
    v2i pf[4]; unsigned tsum = 0;
    for (int kt = 0; kt < 4; ++kt) { unsigned lo = 0, hi = 0;
      for (int i = 0; i < 8; ++i) { const float p = __builtin_amdgcn_exp2f(s[kt][i] - tile_m); if (i < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(p, i, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(p, i - 4, hi); }
      pf[kt] = v2i{(int)lo, (int)hi}; tsum = __builtin_amdgcn_sad_u8(hi, 0, __builtin_amdgcn_sad_u8(lo, 0, tsum)); }
    float ts = (float)tsum; ts += __shfl_xor(ts, 16, 32); d_run += ts * tscale;
    for (int dt = 0; dt < 8; ++dt) { v8i acc; for (int i = 0; i < 8; ++i) acc[i] = BIAS_BITS;
      for (int kt = 0; kt < 4; ++kt) acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Vs[dt * 16 + col][kt * 16 + half * 8], false, pf[kt], acc, false);
      for (int i = 0; i < 8; ++i) o[dt][i] = fmaf(__int_as_float(acc[i]), tscale, o[dt][i]);
      if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0); }
    o_bias = fmaf(BIAS_F, tscale, o_bias);
    if ((++it & 7) == 0) { for (int t = 0; t < 8; ++t) o[t] -= o_bias; o_bias = 0.0f; }
  }
  for (int t = 0; t < 8; ++t) o[t] -= o_bias;
  if (qi < a.S) {
    const float inv = 1.0f / (d_run * 127.0f); __bf16* ob = a.o + (long)qi * a.otstride + h * D; const unsigned* vm = a.vmax + (long)h * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vm[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[(long)h * a.S + qi] = (m_run + log2f(d_run) - sink0) / LOG2E + a.sink[h];   // undo the per-query shift
  }
}
}  // namespace aq4
