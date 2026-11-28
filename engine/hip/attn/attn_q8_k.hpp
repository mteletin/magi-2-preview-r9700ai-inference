#pragma once
// MAGI-2 attention v3 for gfx1201: INT8 Q*K^T (iu8 WMMA) + FP8 P*V (e4m3 WMMA), fp32 online softmax with sink.
// Same S^T / O^T formulation as attn_bf16.hip (lane = query, 8 consecutive keys).
// Quantisation: Q, K per row (token, head) symmetric INT8 (absmax/127); V per channel (head, d) FP8 e4m3 (absmax/448), stored
// transposed [b][h][d][Spad]; P = exp2(s - m) scaled by 2^8 before e4m3 so the long tail of small probabilities survives.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
namespace aq8 {
constexpr int D = 128, BN = 64, BM = 128, WAVES = 8, NT = WAVES * 32;
constexpr float PSCALE = 256.0f;

// ---------------------------------------------------------------- prep kernels
// in-wave Hadamard-128 over a row held as 4 values per lane (dims 4l..4l+3); orthonormal, symmetric
__device__ __forceinline__ void fwht128(float v[4], int l) {
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3]; v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
  for (int o = 1; o < 32; o <<= 1) for (int i = 0; i < 4; ++i) { const float other = __shfl_xor(v[i], o, 32); v[i] = (l & o) ? other - v[i] : v[i] + other; }
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1/sqrt(128)
}

// x [b][t][h][d] bf16 -> x8 [b][h][t][d] int8, scale [b][h][t]; one wave per row
__global__ void quant_rows_i8(const __bf16* x, int8_t* x8, float* sc, int S, int H, long tstride, long bstride, int rot) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; const int b = blockIdx.z, h = blockIdx.y; if (row >= S) return;
  const __bf16* p = x + b * bstride + (long)row * tstride + h * D + l * 4; float v[4], am = 0; for (int i = 0; i < 4; ++i) v[i] = (float)p[i];
  if (rot) fwht128(v, l);
  for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(v[i]));
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  const float s = fmaxf(am / 127.0f, 1e-30f), inv = 1.0f / s; int8_t* q = x8 + (((long)b * H + h) * S + row) * D + l * 4;
  for (int i = 0; i < 4; ++i) q[i] = (int8_t)fmaxf(-127.f, fminf(127.f, rintf(v[i] * inv)));
  if (l == 0) sc[((long)b * H + h) * S + row] = s;
}
__global__ void vmax_kernel(const __bf16* v, unsigned* vmax, int S, int H, long tstride, long bstride) {  // vmax [b][h][d] as float bits
  const int b = blockIdx.z, h = blockIdx.y, d = threadIdx.x; float am = 0; for (int t = blockIdx.x; t < S; t += gridDim.x) am = fmaxf(am, fabsf((float)v[b * bstride + (long)t * tstride + h * D + d]));
  atomicMax(&vmax[((long)b * H + h) * D + d], __float_as_uint(am)); }
__global__ void quant_vt_fp8(const __bf16* v, const unsigned* vmax, uint8_t* vt8, int S, int Spad, int H, long tstride, long bstride) {
  __shared__ float tile[64][D + 1]; const int b = blockIdx.z, h = blockIdx.y, t0 = blockIdx.x * 64;
  for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int r = idx / D, d = idx % D; tile[r][d] = (t0 + r < S) ? (float)v[b * bstride + (long)(t0 + r) * tstride + h * D + d] : 0.0f; }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 32 * D; idx += blockDim.x) { const int d = idx / 32, r = (idx % 32) * 2; const float inv = 448.0f / fmaxf(__uint_as_float(vmax[((long)b * H + h) * D + d]), 1e-30f);
    const int w = __builtin_amdgcn_cvt_pk_fp8_f32(tile[r][d] * inv, tile[r + 1][d] * inv, 0, false);
    *(uint16_t*)&vt8[(((long)b * H + h) * D + d) * Spad + t0 + r] = (uint16_t)(w & 0xFFFF); } }

// ---------------------------------------------------------------- attention
struct Args { const int8_t *q8, *k8; const float *sq, *sk; const uint8_t* vt8; const unsigned* vmax; const float* sink; __bf16* o; float* lse; int S, Spad, H; long obstride, otstride; float scale; };
__global__ __launch_bounds__(NT) void attn_fwd_q8(Args a) {
  __shared__ __attribute__((aligned(16))) int8_t Ks[BN][D + 16];
  __shared__ __attribute__((aligned(16))) uint8_t Vs[D][BN + 16];
  __shared__ float sks[BN];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x * BM + wave * 16 + col; const long bh = (long)b * a.H + h;
  const float LOG2E = 1.4426950408889634f;
  const int8_t* kb = a.k8 + bh * a.S * D; const uint8_t* vb = a.vt8 + bh * D * a.Spad; const float* skb = a.sk + bh * a.S;
  v2i qf[8]; const float sq = qi < a.S ? a.sq[bh * a.S + qi] : 0.0f;
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v2i*)(a.q8 + (bh * a.S + qi) * D + ks * 16 + half * 8); else qf[ks] = v2i{0, 0}; }
  const float qs = sq * a.scale * LOG2E;
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m = a.sink[h] * LOG2E, lsum = 1.0f;
  v4i pk[2], pv[2]; float psk = 0.0f;
  auto load = [&](int k0) {
    for (int j = 0; j < 2; ++j) { const int c = tid + j * NT, r = c / 8, c16 = (c % 8) * 16, key = k0 + r;
      pk[j] = key < a.S ? *(const v4i*)(kb + (long)key * D + c16) : v4i{0, 0, 0, 0};
      const int rv = c / 4, cv = (c % 4) * 16; pv[j] = *(const v4i*)(vb + (long)rv * a.Spad + k0 + cv); }
    if (tid < BN) psk = (k0 + tid < a.S) ? skb[k0 + tid] : 0.0f; };
  auto store = [&]() { for (int j = 0; j < 2; ++j) { const int c = tid + j * NT; *(v4i*)&Ks[c / 8][(c % 8) * 16] = pk[j]; *(v4i*)&Vs[c / 4][(c % 4) * 16] = pv[j]; } if (tid < BN) sks[tid] = psk; };
  load(0);
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    __syncthreads(); store(); __syncthreads();
    if (k0 + BN < a.S) load(k0 + BN);
    v8i st[4];
    for (int kt = 0; kt < 4; ++kt) { st[kt] = v8i{}; for (int ks = 0; ks < 8; ++ks) st[kt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Ks[kt * 16 + col][ks * 16 + half * 8], true, qf[ks], st[kt], false); }
    float s[4][8], bm = -INFINITY;
    for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) { const int kk = kt * 16 + half * 8 + i; float v = (float)st[kt][i] * qs * sks[kk]; if (k0 + kk >= a.S) v = -INFINITY; s[kt][i] = v; bm = fmaxf(bm, v); }
    bm = fmaxf(bm, __shfl_xor(bm, 16, 32));
    const float mn = fmaxf(m, bm), alpha = exp2f(m - mn); float ps = 0.0f; v2i pf[4];
    for (int kt = 0; kt < 4; ++kt) { float p[8]; for (int i = 0; i < 8; ++i) { p[i] = exp2f(s[kt][i] - mn); ps += p[i]; p[i] *= PSCALE; }
      int w0 = __builtin_amdgcn_cvt_pk_fp8_f32(p[0], p[1], 0, false); w0 = __builtin_amdgcn_cvt_pk_fp8_f32(p[2], p[3], w0, true);
      int w1 = __builtin_amdgcn_cvt_pk_fp8_f32(p[4], p[5], 0, false); w1 = __builtin_amdgcn_cvt_pk_fp8_f32(p[6], p[7], w1, true); pf[kt] = v2i{w0, w1}; }
    ps += __shfl_xor(ps, 16, 32); lsum = lsum * alpha + ps; m = mn;
    for (int t = 0; t < 8; ++t) o[t] *= alpha;
    for (int dt = 0; dt < 8; ++dt) for (int kt = 0; kt < 4; ++kt) o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(*(const v2i*)&Vs[dt * 16 + col][kt * 16 + half * 8], pf[kt], o[dt]);
  }
  if (qi < a.S) {
    const float inv = 1.0f / (lsum * PSCALE * 448.0f); __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * D; const unsigned* vm = a.vmax + bh * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vm[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[bh * a.S + qi] = (m + log2f(lsum)) / LOG2E;
  }
}


// ---------------------------------------------------------------- v3b: P*V on the INT8 path (P unsigned 8-bit x255, V int8 per channel), int32 block accumulators
__global__ void quant_vt_i8(const __bf16* v, const unsigned* vmax, int8_t* vt8, int S, int Spad, int H, long tstride, long bstride) {
  __shared__ float tile[64][D + 1]; const int b = blockIdx.z, h = blockIdx.y, t0 = blockIdx.x * 64;
  for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int r = idx / D, d = idx % D; tile[r][d] = (t0 + r < S) ? (float)v[b * bstride + (long)(t0 + r) * tstride + h * D + d] : 0.0f; }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int d = idx / 64, r = idx % 64; const float inv = 127.0f / fmaxf(__uint_as_float(vmax[((long)b * H + h) * D + d]), 1e-30f);
    vt8[(((long)b * H + h) * D + d) * Spad + t0 + r] = (int8_t)fmaxf(-127.f, fminf(127.f, rintf(tile[r][d] * inv))); } }
__global__ __launch_bounds__(NT) void attn_fwd_q8b(Args a) {
  __shared__ __attribute__((aligned(16))) int8_t Ks[BN][D + 16];
  __shared__ __attribute__((aligned(16))) int8_t Vs[D][BN + 16];
  __shared__ float sks[BN];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x * BM + wave * 16 + col; const long bh = (long)b * a.H + h;
  const float LOG2E = 1.4426950408889634f;
  const int8_t* kb = a.k8 + bh * a.S * D; const int8_t* vb = (const int8_t*)a.vt8 + bh * D * a.Spad; const float* skb = a.sk + bh * a.S;
  v2i qf[8]; const float sq = qi < a.S ? a.sq[bh * a.S + qi] : 0.0f;
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v2i*)(a.q8 + (bh * a.S + qi) * D + ks * 16 + half * 8); else qf[ks] = v2i{0, 0}; }
  const float qs = sq * a.scale * LOG2E;
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m = a.sink[h] * LOG2E, lsum = 1.0f;
  v4i pk[2], pv[2]; float psk = 0.0f;
  auto load = [&](int k0) {
    for (int j = 0; j < 2; ++j) { const int c = tid + j * NT, r = c / 8, c16 = (c % 8) * 16, key = k0 + r;
      pk[j] = key < a.S ? *(const v4i*)(kb + (long)key * D + c16) : v4i{0, 0, 0, 0};
      const int rv = c / 4, cv = (c % 4) * 16; pv[j] = *(const v4i*)(vb + (long)rv * a.Spad + k0 + cv); }
    if (tid < BN) psk = (k0 + tid < a.S) ? skb[k0 + tid] : 0.0f; };
  auto store = [&]() { for (int j = 0; j < 2; ++j) { const int c = tid + j * NT; *(v4i*)&Ks[c / 8][(c % 8) * 16] = pk[j]; *(v4i*)&Vs[c / 4][(c % 4) * 16] = pv[j]; } if (tid < BN) sks[tid] = psk; };
  load(0);
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    __syncthreads(); store(); __syncthreads();
    if (k0 + BN < a.S) load(k0 + BN);
    v8i st[4];
    for (int kt = 0; kt < 4; ++kt) { st[kt] = v8i{}; for (int ks = 0; ks < 8; ++ks) st[kt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Ks[kt * 16 + col][ks * 16 + half * 8], true, qf[ks], st[kt], false); }
    float s[4][8], bm = -INFINITY;
    for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) { const int kk = kt * 16 + half * 8 + i; float v = (float)st[kt][i] * qs * sks[kk]; if (k0 + kk >= a.S) v = -INFINITY; s[kt][i] = v; bm = fmaxf(bm, v); }
    bm = fmaxf(bm, __shfl_xor(bm, 16, 32));
    const float mn = fmaxf(m, bm), alpha = exp2f(m - mn); float ps = 0.0f; v2i pf[4];
    for (int kt = 0; kt < 4; ++kt) { unsigned w[2] = {0, 0};
      for (int i = 0; i < 8; ++i) { const float p = exp2f(s[kt][i] - mn); const unsigned u = (unsigned)rintf(p * 255.0f); ps += (float)u; w[i / 4] |= u << ((i % 4) * 8); }
      pf[kt] = v2i{(int)w[0], (int)w[1]}; }
    ps += __shfl_xor(ps, 16, 32); lsum = lsum * alpha + ps * (1.0f / 255.0f); m = mn;   // l from the quantised P (consistent with P*V)
    for (int dt = 0; dt < 8; ++dt) { v8i acc = {}; for (int kt = 0; kt < 4; ++kt) acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Vs[dt * 16 + col][kt * 16 + half * 8], false, pf[kt], acc, false);
      for (int i = 0; i < 8; ++i) o[dt][i] = o[dt][i] * alpha + (float)acc[i] * (1.0f / 255.0f); }
  }
  if (qi < a.S) {
    const float inv = 1.0f / (lsum * 127.0f); __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * D; const unsigned* vm = a.vmax + bh * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vm[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[bh * a.S + qi] = (m + log2f(lsum)) / LOG2E;
  }
}


// ---------------------------------------------------------------- v4: VALU-lean INT8 attention (ideas credited to comfy-kitchen int8_attn.hip, Apache-2.0:
// per-16-key K scales with the tile max taken on int32 scores, P quantised over the full u8 range against the TILE max,
// running max with 2^8 headroom so the output is rarely rescaled, hardware exp2 / u8 packing / byte sums)
__global__ void quant_k_g16(const __bf16* k, int8_t* k8, float* ksc, int S, int Spad, int H, long tstride, long bstride, int rot) {  // per 16-key group scale
  const int g = blockIdx.x, b = blockIdx.z, h = blockIdx.y, t = threadIdx.x / 32 + 0, l = threadIdx.x % 32;  // 512 threads: 16 keys x 32 lanes x 4 d
  const int key = g * 16 + t; float v[4] = {0, 0, 0, 0}, am = 0;
  if (key < S) { const __bf16* p = k + b * bstride + (long)key * tstride + h * D + l * 4; for (int i = 0; i < 4; ++i) v[i] = (float)p[i]; }
  if (rot) fwht128(v, l);
  for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(v[i]));
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  __shared__ float red[16]; if (l == 0) red[t] = am; __syncthreads();
  float gm = 0; for (int i = 0; i < 16; ++i) gm = fmaxf(gm, red[i]); const float sc = fmaxf(gm / 127.0f, 1e-30f), inv = 1.0f / sc;
  int8_t* q = k8 + (((long)b * H + h) * Spad + key) * D + l * 4; for (int i = 0; i < 4; ++i) q[i] = (int8_t)fmaxf(-127.f, fminf(127.f, rintf(v[i] * inv)));
  if (threadIdx.x == 0) ksc[((long)b * H + h) * (Spad / 16) + g] = sc; }
struct Args4 { const int8_t *q8, *k8; const float *sq, *ksc; const int8_t* vt8; const unsigned* vmax; const float* sink; __bf16* o; float* lse; int S, Spad, H; long obstride, otstride; float scale; };
__global__ __launch_bounds__(NT) void attn_fwd_q8v4(Args4 a) {
  __shared__ __attribute__((aligned(16))) int8_t Ks[BN][D + 8];
  __shared__ __attribute__((aligned(16))) int8_t Vs[D][BN + 8];
  __shared__ float kss[BN / 16];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x * BM + wave * 16 + col; const long bh = (long)b * a.H + h;
  const float LOG2E = 1.4426950408889634f, U8OFF = 7.99435343685886f;  // log2(255)
  const int8_t* kb = a.k8 + bh * a.Spad * D; const int8_t* vb = a.vt8 + bh * D * a.Spad; const float* kscb = a.ksc + bh * (a.Spad / 16);
  v2i qf[8]; const float qs = (qi < a.S ? a.sq[bh * a.S + qi] : 0.0f) * a.scale * LOG2E;
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v2i*)(a.q8 + (bh * a.S + qi) * D + ks * 16 + half * 8); else qf[ks] = v2i{0, 0}; }
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m_run = a.sink[h] * LOG2E, d_run = 1.0f;   // sink: exp2(sink - m_run) = 1, value 0
  v2i pk[4]; v2i pv[4]; float pks = 0.0f;
  // K tile: 64 rows x 128 B = 1024 8-byte chunks; Vt tile: 128 rows x 64 B = 1024 chunks; 4 each per thread
  auto load = [&](int k0) { for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; pk[j] = *(const v2i*)(kb + (long)(k0 + c / 16) * D + (c % 16) * 8); pv[j] = *(const v2i*)(vb + (long)(c / 8) * a.Spad + k0 + (c % 8) * 8); }
    if (tid < BN / 16) pks = kscb[k0 / 16 + tid]; };
  auto store = [&]() { for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; *(v2i*)&Ks[c / 16][(c % 16) * 8] = pk[j]; *(v2i*)&Vs[c / 8][(c % 8) * 8] = pv[j]; } if (tid < BN / 16) kss[tid] = pks; };
  load(0);
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    __syncthreads(); store(); __syncthreads();
    if (k0 + BN < a.S) load(k0 + BN);
    v8i st[4];
    for (int kt = 0; kt < 4; ++kt) { st[kt] = v8i{}; for (int ks = 0; ks < 8; ++ks) st[kt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Ks[kt * 16 + col][ks * 16 + half * 8], true, qf[ks], st[kt], false); }
    float tsk[4];
    for (int kt = 0; kt < 4; ++kt) tsk[kt] = kss[kt] * qs;
    if (k0 + BN > a.S) for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) if (k0 + kt * 16 + half * 8 + i >= a.S) st[kt][i] = -(1 << 30);
    float tile_m = -INFINITY;
    for (int kt = 0; kt < 4; ++kt) { int km = st[kt][0]; for (int i = 1; i < 8; ++i) km = max(km, st[kt][i]); tile_m = fmaxf(tile_m, (float)km * tsk[kt]); }
    tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 16, 32)) - U8OFF;
    const bool upd = tile_m > m_run; const float next_m = upd ? tile_m + 8.0f : m_run;
    if (__any(upd)) { const float os = __builtin_amdgcn_exp2f(m_run - next_m); d_run *= os; for (int t = 0; t < 8; ++t) o[t] *= os; }
    const float tscale = __builtin_amdgcn_exp2f(tile_m - next_m); m_run = next_m;
    v2i pf[4]; unsigned tsum = 0;
    for (int kt = 0; kt < 4; ++kt) { unsigned lo = 0, hi = 0;
      for (int i = 0; i < 8; ++i) { const float p = __builtin_amdgcn_exp2f(fmaf((float)st[kt][i], tsk[kt], -tile_m)); if (i < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(p, i, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(p, i - 4, hi); }
      pf[kt] = v2i{(int)lo, (int)hi}; tsum = __builtin_amdgcn_sad_u8(hi, 0, __builtin_amdgcn_sad_u8(lo, 0, tsum)); }
    float ts = (float)tsum; ts += __shfl_xor(ts, 16, 32); d_run += ts * tscale;
    for (int dt = 0; dt < 8; ++dt) { v8i acc = {}; for (int kt = 0; kt < 4; ++kt) acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Vs[dt * 16 + col][kt * 16 + half * 8], false, pf[kt], acc, false);
      for (int i = 0; i < 8; ++i) o[dt][i] = fmaf((float)acc[i], tscale, o[dt][i]); }
  }
  if (qi < a.S) {
    const float inv = 1.0f / (d_run * 127.0f); __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * D; const unsigned* vm = a.vmax + bh * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vm[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[bh * a.S + qi] = (m_run + log2f(d_run)) / LOG2E;
  }
}

__global__ __launch_bounds__(NT) void attn_fwd_q8v5(Args4 a) {
  __shared__ __attribute__((aligned(16))) int8_t Ks[BN][D + 8];
  __shared__ __attribute__((aligned(16))) int8_t Vs[D][BN + 8];
  __shared__ float kss[BN / 16];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x * BM + wave * 16 + col; const long bh = (long)b * a.H + h;
  const float LOG2E = 1.4426950408889634f, U8OFF = 7.99435343685886f;  // log2(255)
  const int8_t* kb = a.k8 + bh * a.Spad * D; const int8_t* vb = a.vt8 + bh * D * a.Spad; const float* kscb = a.ksc + bh * (a.Spad / 16);
  v2i qf[8]; const float qs = (qi < a.S ? a.sq[bh * a.S + qi] : 0.0f) * a.scale * LOG2E;
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v2i*)(a.q8 + (bh * a.S + qi) * D + ks * 16 + half * 8); else qf[ks] = v2i{0, 0}; }
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m_run = a.sink[h] * LOG2E, d_run = 1.0f;   // sink: exp2(sink - m_run) = 1, value 0
  // float-bias conversion: int32 tile partials start at the bits of 1.5*2^23, so the sum's bits ARE the float 1.5*2^23 + x
  // for |x| < 2^22 (x <= 64 keys * 255 * 127 ~ 2.07M); the bias contribution is tracked in o_bias and cancelled every 8 tiles.
  constexpr int BIAS_BITS = 0x4B400000; constexpr float BIAS_F = 12582912.0f; float o_bias = 0.0f; int it = 0;
  v2i pk[4]; v2i pv[4]; float pks = 0.0f;
  // K tile: 64 rows x 128 B = 1024 8-byte chunks; Vt tile: 128 rows x 64 B = 1024 chunks; 4 each per thread
  auto load = [&](int k0) { for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; pk[j] = *(const v2i*)(kb + (long)(k0 + c / 16) * D + (c % 16) * 8); pv[j] = *(const v2i*)(vb + (long)(c / 8) * a.Spad + k0 + (c % 8) * 8); }
    if (tid < BN / 16) pks = kscb[k0 / 16 + tid]; };
  auto store = [&]() { for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; *(v2i*)&Ks[c / 16][(c % 16) * 8] = pk[j]; *(v2i*)&Vs[c / 8][(c % 8) * 8] = pv[j]; } if (tid < BN / 16) kss[tid] = pks; };
  load(0);
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    __syncthreads(); store(); __syncthreads();
    if (k0 + BN < a.S) load(k0 + BN);
    v8i st[4];
    for (int kt = 0; kt < 4; ++kt) { st[kt] = v8i{}; for (int ks = 0; ks < 8; ++ks) st[kt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Ks[kt * 16 + col][ks * 16 + half * 8], true, qf[ks], st[kt], false); }
    float tsk[4];
    for (int kt = 0; kt < 4; ++kt) tsk[kt] = kss[kt] * qs;
    if (k0 + BN > a.S) for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) if (k0 + kt * 16 + half * 8 + i >= a.S) st[kt][i] = -(1 << 30);
    float tile_m = -INFINITY;
    for (int kt = 0; kt < 4; ++kt) { int km = st[kt][0]; for (int i = 1; i < 8; ++i) km = max(km, st[kt][i]); tile_m = fmaxf(tile_m, (float)km * tsk[kt]); }
    tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 16, 32)) - U8OFF;
    const bool upd = tile_m > m_run; const float next_m = upd ? tile_m + 8.0f : m_run;
    if (__any(upd)) { const float os = __builtin_amdgcn_exp2f(m_run - next_m); d_run *= os; o_bias *= os; for (int t = 0; t < 8; ++t) o[t] *= os; }
    const float tscale = __builtin_amdgcn_exp2f(tile_m - next_m); m_run = next_m;
    v2i pf[4]; unsigned tsum = 0;
    for (int kt = 0; kt < 4; ++kt) { unsigned lo = 0, hi = 0;
      for (int i = 0; i < 8; ++i) { const float p = __builtin_amdgcn_exp2f(fmaf((float)st[kt][i], tsk[kt], -tile_m)); if (i < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(p, i, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(p, i - 4, hi); }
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
    const float inv = 1.0f / (d_run * 127.0f); __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * D; const unsigned* vm = a.vmax + bh * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vm[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[bh * a.S + qi] = (m_run + log2f(d_run)) / LOG2E;
  }
}

// ---------------------------------------------------------------- v6: v5 + cheaper tile turnover + skipping what cannot matter
// (1) LDS-only barriers: __syncthreads() also waits for outstanding GLOBAL loads, so the next tile's prefetch could not overlap this
//     tile's work (same finding as in the GEMM core, C050).
// (2) V^T stored per key tile, [h][Spad/64][128][64]: a tile is one contiguous 8 KB run instead of 128 strided 64-byte rows.
// (3) Tile skip: after the score WMMAs, if for EVERY query of the wave the tile's best score is more than `skip` (log2 units) below
//     that query's running maximum, the 32 exponentials and the 32 value WMMAs of the tile are not executed.
// (4) A 16-key group whose 8-bit probabilities are zero for the whole wave skips its value WMMAs.
// skip = 1e30 disables (3). STAT = 1 adds counters: stat[0] wave-tiles, [1] skipped, [2] zero 16-key groups in processed tiles,
// [3] processed tiles, [4..7] wave-tiles whose margin is below -12, -16, -20, -24.
__device__ __forceinline__ void lds_bar() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); }
__global__ void quant_vt_i8_tiled(const __bf16* v, const unsigned* vmax, int8_t* vt8, int S, int Spad, int H, long tstride, long bstride, int kt = 64) {   // kt: keys per tile of the destination layout [h][Spad/kt][128][kt]
  __shared__ float tile[64][D + 1]; const int b = blockIdx.z, h = blockIdx.y, t0 = blockIdx.x * 64;
  for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int r = idx / D, d = idx % D; tile[r][d] = (t0 + r < S) ? (float)v[b * bstride + (long)(t0 + r) * tstride + h * D + d] : 0.0f; }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int d = idx / 64, r = idx % 64; const float inv = 127.0f / fmaxf(__uint_as_float(vmax[((long)b * H + h) * D + d]), 1e-30f);
    vt8[((((long)b * H + h) * (Spad / kt) + t0 / kt) * D + d) * kt + t0 % kt + r] = (int8_t)fmaxf(-127.f, fminf(127.f, rintf(tile[r][d] * inv))); } }
struct Args6 { const int8_t *q8, *k8; const float *sq, *ksc; const int8_t* vt8t; const unsigned* vmax; const float* sink; __bf16* o; float* lse; int S, Spad, H; long obstride, otstride; float scale, skip; unsigned* stat; int qb0 = 0; };   // qb0: first query block of this launch (a launch may cover a range of query blocks)
// VT: keys per tile of the V^T layout it reads (64, or 128 = the layout v7 uses, so both kernels can share one V buffer)
template <int STAT, int NZ = 1, int BAR = 1, int VT = 64>
__global__ __launch_bounds__(NT) void attn_fwd_q8v6(Args6 a) {
  __shared__ __attribute__((aligned(16))) int8_t Ks[BN][D + 8];
  __shared__ __attribute__((aligned(16))) int8_t Vs[D][BN + 8];
  __shared__ float kss[BN / 16];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int b = blockIdx.z, h = blockIdx.y, qi = (blockIdx.x + a.qb0) * BM + wave * 16 + col; const long bh = (long)b * a.H + h;
  const float LOG2E = 1.4426950408889634f, U8OFF = 7.99435343685886f;  // log2(255)
  const int8_t* kb = a.k8 + bh * a.Spad * D; const int8_t* vb = a.vt8t + bh * (a.Spad / VT) * (D * VT); const float* kscb = a.ksc + bh * (a.Spad / 16);
  v2i qf[8]; const float qs = (qi < a.S ? a.sq[bh * a.S + qi] : 0.0f) * a.scale * LOG2E;
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v2i*)(a.q8 + (bh * a.S + qi) * D + ks * 16 + half * 8); else qf[ks] = v2i{0, 0}; }
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m_run = a.sink[h] * LOG2E, d_run = 1.0f;
  constexpr int BIAS_BITS = 0x4B400000; constexpr float BIAS_F = 12582912.0f; float o_bias = 0.0f; int it = 0;
  v2i pk[4]; v2i pv[4]; float pks = 0.0f;
  auto load = [&](int k0) { for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; pk[j] = *(const v2i*)(kb + (long)k0 * D + c * 8); pv[j] = *(const v2i*)(vb + ((long)(k0 / VT) * D + c / 8) * VT + k0 % VT + (c % 8) * 8); } if (tid < BN / 16) pks = kscb[k0 / 16 + tid]; };
  auto store = [&]() { for (int j = 0; j < 4; ++j) { const int c = tid + j * NT; *(v2i*)&Ks[c / 16][(c % 16) * 8] = pk[j]; *(v2i*)&Vs[c / 8][(c % 8) * 8] = pv[j]; } if (tid < BN / 16) kss[tid] = pks; };
  load(0);
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    if (BAR) lds_bar(); else __syncthreads(); store(); if (BAR) lds_bar(); else __syncthreads();
    if (k0 + BN < a.S) load(k0 + BN);
    v8i st[4];
    for (int kt = 0; kt < 4; ++kt) { st[kt] = v8i{}; for (int ks = 0; ks < 8; ++ks) st[kt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Ks[kt * 16 + col][ks * 16 + half * 8], true, qf[ks], st[kt], false); }
    float tsk[4];
    for (int kt = 0; kt < 4; ++kt) tsk[kt] = kss[kt] * qs;
    const bool last = k0 + BN > a.S;   // padding keys: lowest score, and a 16-key group made only of padding gets scale 1 (its own scale is ~0, which turned the masked scores into 0 in v5)
    if (__builtin_expect(last, 0)) for (int kt = 0; kt < 4; ++kt) { if (k0 + kt * 16 >= a.S) tsk[kt] = 1.0f; for (int i = 0; i < 8; ++i) if (k0 + kt * 16 + half * 8 + i >= a.S) st[kt][i] = -(1 << 30); }
    float tile_m = -INFINITY;
    for (int kt = 0; kt < 4; ++kt) { int km = st[kt][0]; for (int i = 1; i < 8; ++i) km = max(km, st[kt][i]); tile_m = fmaxf(tile_m, (float)km * tsk[kt]); }
    tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 16, 32)) - U8OFF;
    if (STAT) { float mg = tile_m + 8.0f - m_run; for (int o2 = 16; o2; o2 >>= 1) mg = fmaxf(mg, __shfl_xor(mg, o2, 32)); if (l == 0) { atomicAdd(&a.stat[0], 1u); for (int i = 0; i < 4; ++i) if (mg < -(12.0f + 4.0f * i)) atomicAdd(&a.stat[4 + i], 1u); } }
    if (!__any(tile_m + 8.0f > m_run - a.skip)) { if (STAT && l == 0) atomicAdd(&a.stat[1], 1u); continue; }
    const bool upd = tile_m > m_run; const float next_m = upd ? tile_m + 8.0f : m_run;
    if (__any(upd)) { const float os = __builtin_amdgcn_exp2f(m_run - next_m); d_run *= os; o_bias *= os; for (int t = 0; t < 8; ++t) o[t] *= os; }
    const float tscale = __builtin_amdgcn_exp2f(tile_m - next_m); m_run = next_m;
    v2i pf[4]; unsigned tsum = 0; int nz[4];
    for (int kt = 0; kt < 4; ++kt) { unsigned lo = 0, hi = 0;
      for (int i = 0; i < 8; ++i) { const float p = __builtin_amdgcn_exp2f(fmaf((float)st[kt][i], tsk[kt], -tile_m)); if (i < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(p, i, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(p, i - 4, hi); }
      if (__builtin_expect(last, 0)) { unsigned ml = 0, mh = 0; for (int i = 0; i < 8; ++i) if (k0 + kt * 16 + half * 8 + i < a.S) { if (i < 4) ml |= 0xFFu << (8 * i); else mh |= 0xFFu << (8 * (i - 4)); } lo &= ml; hi &= mh; }
      pf[kt] = v2i{(int)lo, (int)hi}; tsum = __builtin_amdgcn_sad_u8(hi, 0, __builtin_amdgcn_sad_u8(lo, 0, tsum)); nz[kt] = (NZ || STAT) ? __any((lo | hi) != 0u) : 1; }
    if (STAT && l == 0) { atomicAdd(&a.stat[3], 1u); atomicAdd(&a.stat[2], (unsigned)(4 - (nz[0] != 0) - (nz[1] != 0) - (nz[2] != 0) - (nz[3] != 0))); }
    float ts = (float)tsum; ts += __shfl_xor(ts, 16, 32); d_run += ts * tscale;
    for (int dt = 0; dt < 8; ++dt) { v8i acc; for (int i = 0; i < 8; ++i) acc[i] = BIAS_BITS;
      for (int kt = 0; kt < 4; ++kt) if (!NZ || nz[kt]) acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Vs[dt * 16 + col][kt * 16 + half * 8], false, pf[kt], acc, false);
      for (int i = 0; i < 8; ++i) o[dt][i] = fmaf(__int_as_float(acc[i]), tscale, o[dt][i]);
      if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0); }
    o_bias = fmaf(BIAS_F, tscale, o_bias);
    if ((++it & 7) == 0) { for (int t = 0; t < 8; ++t) o[t] -= o_bias; o_bias = 0.0f; }
  }
  for (int t = 0; t < 8; ++t) o[t] -= o_bias;
  if (qi < a.S) {
    const float inv = 1.0f / (d_run * 127.0f); __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * D; const unsigned* vm = a.vmax + bh * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vm[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[bh * a.S + qi] = (m_run + log2f(d_run)) / LOG2E;
  }
}

// ---------------------------------------------------------------- v7: fewer scalar operations per score (attention on real data is
// dense: skipping key tiles saves a few percent at best and conditional WMMAs cost 15%, results/gpu_attn_v6_first.txt)
// Per 64 scores of a lane v5 spends ~320 scalar instructions next to 64 WMMAs; v7 spends ~210 next to the same WMMAs:
//  - key tile of 128 instead of 64: the value product accumulates in int32 over 128 keys (128 * 255 * 127 < 2^22, the limit of the
//    float-bias trick), so the int->float fold into the output happens once per 128 keys instead of once per 64; half the barriers;
//  - the score accumulators also start at the bits of 1.5 * 2^23 (|q.k| <= 127 * 127 * 128 < 2^22): their bits are read as floats
//    and the bias is folded into the constant of the exponent's multiply-add, so no int->float conversion per score;
//  - P is quantised to 8 bits against the best score of the 128-key tile (v5: of the 64-key tile).
// Also fixed here: a 16-key group made only of padding has a ~0 scale, so its masked scores came out as 0 instead of -inf in v5 and
// entered the row's sum as weight-1 keys with zero value (matters only when a sequence has 16+ padding keys and scores are low).
// Needs Spad % 128 == 0 and V^T tiled per 128 keys (quant_vt_i8_tiled with kt = 128). Same Args6 (skip / stat unused).
constexpr int BN7 = 128;
__global__ __launch_bounds__(NT) void attn_fwd_q8v7(Args6 a) {
  __shared__ __attribute__((aligned(16))) int8_t Ks[BN7][D + 8];
  __shared__ __attribute__((aligned(16))) int8_t Vs[D][BN7 + 8];
  __shared__ float kss[BN7 / 16];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int b = blockIdx.z, h = blockIdx.y, qi = (blockIdx.x + a.qb0) * BM + wave * 16 + col; const long bh = (long)b * a.H + h;
  const float LOG2E = 1.4426950408889634f, U8OFF = 7.99435343685886f;  // log2(255)
  const int8_t* kb = a.k8 + bh * a.Spad * D; const int8_t* vb = a.vt8t + bh * (a.Spad / BN7) * (D * BN7); const float* kscb = a.ksc + bh * (a.Spad / 16);
  v2i qf[8]; const float qs = (qi < a.S ? a.sq[bh * a.S + qi] : 0.0f) * a.scale * LOG2E;
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v2i*)(a.q8 + (bh * a.S + qi) * D + ks * 16 + half * 8); else qf[ks] = v2i{0, 0}; }
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m_run = a.sink[h] * LOG2E, d_run = 1.0f;
  constexpr int BIAS_BITS = 0x4B400000; constexpr float BIAS_F = 12582912.0f; float o_bias = 0.0f; int it = 0;
  // K tile: 128 keys x 128 B, V^T tile: 128 dims x 128 keys: 2048 8-byte chunks each, 8 per thread, both contiguous in memory
  // global -> LDS at the top of each tile, no register prefetch: with 64 score accumulators live, 32 prefetch registers push the
  // kernel past 256 VGPRs (220 bytes of scratch, 2x slower), and overlapping the loads with compute measured as worth nothing (v6)
  auto fill = [&](int k0) { for (int j = 0; j < 8; ++j) { const int c = tid + j * NT; *(v2i*)&Ks[c / 16][(c % 16) * 8] = *(const v2i*)(kb + (long)k0 * D + c * 8); *(v2i*)&Vs[c / 16][(c % 16) * 8] = *(const v2i*)(vb + (long)(k0 / BN7) * (D * BN7) + c * 8); }
    if (tid < BN7 / 16) kss[tid] = kscb[k0 / 16 + tid]; };
  for (int k0 = 0; k0 < a.S; k0 += BN7) {
    lds_bar(); fill(k0); lds_bar();
    v8i st[8];
    for (int kt = 0; kt < 8; ++kt) { for (int i = 0; i < 8; ++i) st[kt][i] = BIAS_BITS; for (int ks = 0; ks < 8; ++ks) st[kt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Ks[kt * 16 + col][ks * 16 + half * 8], true, qf[ks], st[kt], false);
      __builtin_amdgcn_sched_barrier(0); }
    float tsk[8]; for (int kt = 0; kt < 8; ++kt) tsk[kt] = kss[kt] * qs;
    const bool last = k0 + BN7 > a.S;   // uniform over the workgroup
    float tile_m = -INFINITY;
    if (__builtin_expect(last, 0)) {   // padding keys: lowest representable score, and a group made only of padding gets scale 1 so that it stays lowest
      for (int kt = 0; kt < 8; ++kt) { if (k0 + kt * 16 >= a.S) tsk[kt] = 1.0f; for (int i = 0; i < 8; ++i) if (k0 + kt * 16 + half * 8 + i >= a.S) st[kt][i] = BIAS_BITS - 4000000; } }
    for (int kt = 0; kt < 8; ++kt) { int km = st[kt][0]; for (int i = 1; i < 8; ++i) km = max(km, st[kt][i]); tile_m = fmaxf(tile_m, (__int_as_float(km) - BIAS_F) * tsk[kt]); }
    tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 16, 32)) - U8OFF;
    const bool upd = tile_m > m_run; const float next_m = upd ? tile_m + 8.0f : m_run;
    if (__any(upd)) { const float os = __builtin_amdgcn_exp2f(m_run - next_m); d_run *= os; o_bias *= os; for (int t = 0; t < 8; ++t) o[t] *= os; }
    const float tscale = __builtin_amdgcn_exp2f(tile_m - next_m); m_run = next_m;
    v2i pf[8]; unsigned tsum = 0;
    for (int kt = 0; kt < 8; ++kt) { unsigned lo = 0, hi = 0; const float c = fmaf(-BIAS_F, tsk[kt], -tile_m);
      for (int i = 0; i < 8; ++i) { const float p = __builtin_amdgcn_exp2f(fmaf(__int_as_float(st[kt][i]), tsk[kt], c)); if (i < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(p, i, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(p, i - 4, hi); }
      if (__builtin_expect(last, 0)) { unsigned ml = 0, mh = 0; for (int i = 0; i < 8; ++i) if (k0 + kt * 16 + half * 8 + i < a.S) { if (i < 4) ml |= 0xFFu << (8 * i); else mh |= 0xFFu << (8 * (i - 4)); } lo &= ml; hi &= mh; }   // padding keys carry no weight
      pf[kt] = v2i{(int)lo, (int)hi}; tsum = __builtin_amdgcn_sad_u8(hi, 0, __builtin_amdgcn_sad_u8(lo, 0, tsum)); }
    float ts = (float)tsum; ts += __shfl_xor(ts, 16, 32); d_run += ts * tscale;
    for (int dt = 0; dt < 8; ++dt) { v8i acc; for (int i = 0; i < 8; ++i) acc[i] = BIAS_BITS;
      for (int kt = 0; kt < 8; ++kt) acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Vs[dt * 16 + col][kt * 16 + half * 8], false, pf[kt], acc, false);
      for (int i = 0; i < 8; ++i) o[dt][i] = fmaf(__int_as_float(acc[i]), tscale, o[dt][i]);
      __builtin_amdgcn_sched_barrier(0); }
    o_bias = fmaf(BIAS_F, tscale, o_bias);
    if ((++it & 7) == 0) { for (int t = 0; t < 8; ++t) o[t] -= o_bias; o_bias = 0.0f; }
  }
  for (int t = 0; t < 8; ++t) o[t] -= o_bias;
  if (qi < a.S) {
    const float inv = 1.0f / (d_run * 127.0f); __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * D; const unsigned* vm = a.vmax + bh * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vm[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[bh * a.S + qi] = (m_run + log2f(d_run)) / LOG2E;
  }
}

// ---------------------------------------------------------------- fp32 reference on bf16 inputs (layout [b][t][h][d])
__global__ void attn_ref(const __bf16* q, const __bf16* k, const __bf16* v, const float* sink, float* out, int S, int H, float scale, int rows) {
  const int qi = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y, b = blockIdx.z; if (qi >= rows) return;
  const long bs = (long)S * H * D, ts = (long)H * D; float qq[D]; for (int d = 0; d < D; ++d) qq[d] = (float)q[b * bs + qi * ts + h * D + d];
  float m = sink[h]; for (int j = 0; j < S; ++j) { float s = 0; for (int d = 0; d < D; ++d) s += qq[d] * (float)k[b * bs + j * ts + h * D + d]; m = fmaxf(m, s * scale); }
  float acc[D] = {0}; double den = exp((double)sink[h] - m);
  for (int j = 0; j < S; ++j) { float s = 0; for (int d = 0; d < D; ++d) s += qq[d] * (float)k[b * bs + j * ts + h * D + d]; const float p = expf(s * scale - m); den += p; for (int d = 0; d < D; ++d) acc[d] += p * (float)v[b * bs + j * ts + h * D + d]; }
  for (int d = 0; d < D; ++d) out[((long)(b * rows + qi) * H + h) * D + d] = (float)(acc[d] / den); }

// Engine entry point. Video queries (all query blocks that lie entirely inside the first nvq tokens) run v7; the remaining blocks,
// which hold every audio and text query, run v6 with the 64-key probability reference: on real data v7 costs audio queries up to
// 0.5 points of error in a few layers (results/gpu_attn_replay_v7.txt) and they are 0.5% of the queries, so they keep the finer path.
// V^T must be in the 128-key tiled layout (quant_vt_i8_tiled(..., 128)); Spad % 128 == 0.
static void launch_attention(Args6 a, int nvq) { const int nb = (a.S + BM - 1) / BM, bv = nvq / BM;
  if (bv > 0) { a.qb0 = 0; attn_fwd_q8v7<<<dim3(bv, a.H, 1), NT>>>(a); }
  if (nb > bv) { a.qb0 = bv; attn_fwd_q8v6<0, 0, 1, 128><<<dim3(nb - bv, a.H, 1), NT>>>(a); } }
}  // namespace aq8
