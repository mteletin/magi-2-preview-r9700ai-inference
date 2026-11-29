// MAGI-2 refiner kernels for gfx1201 (everything the refiner needs beyond the shared W8A8 GEMM, rotq8 and smalln_gemm).
// Residual state: x [rows][4096] fp32 (the reference keeps it in fp32); branch outputs are bf16 and are added inside the next
// sweep, so the state is read and written once per branch:
//   in_rotq   [x += previous branch output] -> RMSNorm x gain -> bf16 -> ConvRot rotation -> INT8 codes with one scale per
//             (row, 256-group), tiled for the GEMM [-> bf16 copy for the gate GEMM]
// Rows are laid out in TILES of 128 slots. A video tile is one block of the window attention (8x4x4 latent positions; the valid
// positions first, phantom slots after them), so a GEMM row tile, an attention query block and an attention key tile coincide.
//   q_prep    per (row, query head): RMSNorm x gain, RoPE, Hadamard-128, INT8 + scale                  q8 [row][32][128], sq [row][32]
//   k_prep    per (16 keys, key head): the same, one scale per 16 keys                                  k8 [tile][8][128 keys][128], ksc [tile][8][8]
//   vmax      per (key head, channel): max |V| over the valid rows (as float bits, for a max across cards)
//   vt_prep   V -> INT8 per channel, transposed per tile                                                vt8 [tile][8][128 dims][128 keys]
//   attn_win  INT8 attention of one query tile and one query head over a LIST of key tiles (its window blocks + every text
//             tile), the arithmetic of aq8::attn_fwd_q8v7 without the sink; PART = 1 leaves the result unnormalised
//             (output sums, running maximum, denominator) so that partial results over disjoint key sets can be merged
//   g4_rotq   SwiGLU output (10920 wide) -> Hadamard per 4 -> INT8 with one scale per (row, 256 columns), K padded to 11008
//   pre       fp32 embedding of latent rows / text rows;  post_rms + post_proj: final RMSNorm and projection in fp32
#pragma once
#include "../layer/layer_k.hpp"
namespace rk {
using g8::f2bf; using g8::wmma_bf16;
typedef float v4f __attribute__((ext_vector_type(4)));
constexpr int HID = 4096, HQ = 32, HKV = 8, GQ = HQ / HKV, D = 128, NQKV = HID + 2 * HKV * D, TB = 128, MLP = 10920, MLPK = 11008, MLPG = MLPK / 256, NG = HID / 256;

// in [rows][K] fp32, wt [K][4096] (transposed weight), bias [4096] -> x [rows][4096] fp32
__global__ void pre(const float* in, const float* wt, const float* bias, float* x, int rows, int K) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x, t = idx / (HID / 8); if (t >= rows) return; const int nb = (int)(idx % (HID / 8)) * 8;
  v8f acc = *(const v8f*)(bias + nb); const float* xr = in + t * K;
  for (int k = 0; k < K; ++k) { const float xv = xr[k]; const v8f w = *(const v8f*)(wt + (long)k * HID + nb); for (int e = 0; e < 8; ++e) acc[e] += xv * w[e]; }
  *(v8f*)(x + t * HID + nb) = acc;
}

// One wave per row. q [rows/128][64][128][64], xn (optional) bf16 [rows][4096], gain [4096] = weight + 1.
// GS = 1: one scale per (row, 256-group), xs [rows][16]. GS = 0: one scale per row, xs [rows] (the rotation runs twice: once to
// find the row maximum, once to quantise; the faster 4x4-tile GEMM needs a single scale per row).
template <int GS>
__global__ void in_rotq(float* x, const __bf16* add, const float* gain, int8_t* q, float* xs, __bf16* xn, int rows, float eps) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16; if (row >= rows) return;
  const int lo = 16 * col + half * 8; float* xr = x + (long)row * HID + lo; v8f v[NG]; float ss = 0.0f;
  for (int g = 0; g < NG; ++g) { v8f a = *(const v8f*)(xr + g * 256);
    if (add) { const v8bf b = *(const v8bf*)(add + (long)row * HID + g * 256 + lo); for (int i = 0; i < 8; ++i) a[i] += (float)b[i]; *(v8f*)(xr + g * 256) = a; }
    v[g] = a; for (int i = 0; i < 8; ++i) ss += a[i] * a[i]; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float r = 1.0f / sqrtf(ss / (float)HID + eps); v8bf hf; for (int i = 0; i < 8; ++i) hf[i] = (__bf16)g8::h16(col, half * 8 + i);
  float rowmax = 0.0f;
  if (!GS) { for (int g = 0; g < NG; ++g) { const v8f gn = *(const v8f*)(gain + g * 256 + lo); v8f t; for (int i = 0; i < 8; ++i) t[i] = v[g][i] * r * gn[i];
      const v8f d1 = wmma_bf16(f2bf(t), hf, v8f{}); const v8f rr = wmma_bf16(hf, f2bf(d1), v8f{}); for (int i = 0; i < 8; ++i) rowmax = fmaxf(rowmax, fabsf(rr[i])); }
    for (int o = 16; o; o >>= 1) rowmax = fmaxf(rowmax, __shfl_xor(rowmax, o, 32)); if (l == 0) xs[row] = fmaxf(rowmax / 127.0f, 1e-30f); }
  for (int g = 0; g < NG; ++g) { const v8f gn = *(const v8f*)(gain + g * 256 + lo); v8f t; for (int i = 0; i < 8; ++i) t[i] = v[g][i] * r * gn[i]; const v8bf gf = f2bf(t);
    if (xn) *(v8bf*)(xn + (long)row * HID + g * 256 + lo) = gf;
    const v8f d1 = wmma_bf16(gf, hf, v8f{}); const v8f rr = wmma_bf16(hf, f2bf(d1), v8f{});
    float a = rowmax; if (GS) { a = 0.0f; for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(rr[i])); for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32)); }
    const float sc = fmaxf(a / 127.0f, 1e-30f), inv = 1.0f / sc; unsigned plo = 0, phi = 0;
    for (int i = 0; i < 8; ++i) { const float u = fmaf(rr[i], inv, 128.0f); if (i < 4) plo = __builtin_amdgcn_cvt_pk_u8_f32(u, i, plo); else phi = __builtin_amdgcn_cvt_pk_u8_f32(u, i - 4, phi); }
    plo ^= 0x80808080u; phi ^= 0x80808080u;
    *(v2i*)(q + ((long)(row / TB) * (HID / 64) + g * 4 + col / 4) * ((long)TB * 64) + (row % TB) * 64 + 16 * (col % 4) + half * 8) = v2i{(int)plo, (int)phi};
    if (GS && l == 0) xs[(long)row * NG + g] = sc; }
}

// q: [rows][32][128] bf16 with row stride ld. One wave per (row, head). qn1 [128] = norm weight + 1; rcos / rsin [rows][48].
__global__ void q_prep(const __bf16* q, long ld, const float* qn1, const float* rcos, const float* rsin, int8_t* q8, float* sq, int rows, float eps) {
  const long wv = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; const int l = threadIdx.x % 32; const long row = wv / HQ; if (row >= rows) return; const int h = (int)(wv % HQ);
  const v4bf in = *(const v4bf*)(q + row * ld + h * D + l * 4); float t[4], ss = 0.0f; for (int i = 0; i < 4; ++i) { t[i] = (float)in[i]; ss += t[i] * t[i]; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float r = 1.0f / sqrtf(ss / 128.0f + eps); const float* gp = qn1 + l * 4; for (int i = 0; i < 4; ++i) t[i] *= r * gp[i];
  const int lp = l < 12 ? l + 12 : (l < 24 ? l - 12 : l), f0 = (l % 12) * 4; const float* cp = rcos + row * 48 + f0; const float* sp = rsin + row * 48 + f0; float y[4];
  for (int i = 0; i < 4; ++i) { const float other = __shfl(t[i], lp, 32); y[i] = t[i]; if (l < 12) y[i] = t[i] * cp[i] - other * sp[i]; else if (l < 24) y[i] = t[i] * cp[i] + other * sp[i]; }
  aq8::fwht128(y, l);
  float am = 0.0f; for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(y[i])); for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  const float s = fmaxf(am / 127.0f, 1e-30f), inv = 1.0f / s; unsigned pq = 0; for (int i = 0; i < 4; ++i) pq = __builtin_amdgcn_cvt_pk_u8_f32(fmaf(y[i], inv, 128.0f), i, pq);
  *(unsigned*)(q8 + (row * HQ + h) * D + l * 4) = pq ^ 0x80808080u; if (l == 0) sq[row * HQ + h] = s;
}

// k: [rows][8][128] bf16 with row stride ld; rows is a multiple of 128. One workgroup = 16 keys of one key head (16 waves).
// k8 / ksc point at the first destination tile.
__global__ void k_prep(const __bf16* k, long ld, const float* kn1, const float* rcos, const float* rsin, int8_t* k8, float* ksc, float eps) {
  __shared__ float red[16];
  const int grp = blockIdx.x, g = blockIdx.y, w = threadIdx.x / 32, l = threadIdx.x % 32; const long row = (long)grp * 16 + w;
  const v4bf in = *(const v4bf*)(k + row * ld + g * D + l * 4); float t[4], ss = 0.0f; for (int i = 0; i < 4; ++i) { t[i] = (float)in[i]; ss += t[i] * t[i]; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float r = 1.0f / sqrtf(ss / 128.0f + eps); const float* gp = kn1 + l * 4; for (int i = 0; i < 4; ++i) t[i] *= r * gp[i];
  const int lp = l < 12 ? l + 12 : (l < 24 ? l - 12 : l), f0 = (l % 12) * 4; const float* cp = rcos + row * 48 + f0; const float* sp = rsin + row * 48 + f0; float y[4];
  for (int i = 0; i < 4; ++i) { const float other = __shfl(t[i], lp, 32); y[i] = t[i]; if (l < 12) y[i] = t[i] * cp[i] - other * sp[i]; else if (l < 24) y[i] = t[i] * cp[i] + other * sp[i]; }
  aq8::fwht128(y, l);
  float am = 0.0f; for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(y[i])); for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  if (l == 0) red[w] = am; __syncthreads();
  float gm = 0.0f; for (int i = 0; i < 16; ++i) gm = fmaxf(gm, red[i]);
  const float s = fmaxf(gm / 127.0f, 1e-30f), inv = 1.0f / s; unsigned pk = 0; for (int i = 0; i < 4; ++i) pk = __builtin_amdgcn_cvt_pk_u8_f32(fmaf(y[i], inv, 128.0f), i, pk);
  const long tg = (row / TB) * HKV + g; *(unsigned*)(k8 + (tg * TB + row % TB) * D + l * 4) = pk ^ 0x80808080u;
  if (threadIdx.x == 0) ksc[tg * 8 + (row % TB) / 16] = s;
}

// v: [rows][8][128] bf16 with row stride ld. vm [8][128] holds float bits (non-negative floats order like unsigned integers).
__global__ void vmax(const __bf16* v, long ld, const unsigned char* valid, unsigned* vm, int rows) {
  const int g = blockIdx.y, d = threadIdx.x; float am = 0.0f; for (int t = blockIdx.x; t < rows; t += gridDim.x) if (valid[t]) am = fmaxf(am, fabsf((float)v[(long)t * ld + g * D + d]));
  atomicMax(&vm[g * D + d], __float_as_uint(am));
}
// grid (tiles, 8), 256 threads. vt8 points at the first destination tile.
__global__ void vt_prep(const __bf16* v, long ld, const unsigned* vm, int8_t* vt8) {
  __shared__ float tile[64][D + 1]; const int tl = blockIdx.x, g = blockIdx.y;
  for (int hf = 0; hf < 2; ++hf) { const long t0 = (long)tl * TB + hf * 64;
    for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int r = idx / D, d = idx % D; tile[r][d] = (float)v[(t0 + r) * ld + g * D + d]; }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int d = idx / 64, r = idx % 64; const float inv = 127.0f / fmaxf(__uint_as_float(vm[g * D + d]), 1e-30f);
      vt8[(((long)tl * HKV + g) * D + d) * TB + hf * 64 + r] = (int8_t)fmaxf(-127.f, fminf(127.f, rintf(tile[r][d] * inv))); }
    __syncthreads(); }
}

// Window attention. Grid (query tiles, 32 query heads), 256 threads (8 waves x 16 queries). Query head h reads key/value head h / 4.
//   list: key-tile ids. lstride > 0: row qt of the table holds the cnt[qt] tiles of query tile qt; lstride = 0: all query tiles
//   share the first ncommon entries. nvalid[key tile] = number of real keys in it (they come first).
//   PART = 0: o [row][4096] bf16 = softmax(q.k) . v.   PART = 1: po [q][32][128] = unnormalised sums (in units of vmax / 127),
//   pm [q][32] = running maximum (log2 units), pd [q][32] = denominator; q counts from the first query tile of the launch.
struct WArgs { const int8_t* q8; const float* sq; const int8_t* k8; const float* ksc; const int8_t* vt8; const unsigned* vmax; const int* list; const int* cnt; const int* nvalid;
  int lstride, ncommon, qt0; __bf16* o; float *po, *pm, *pd; float scale; };
template <int PART>
__global__ __launch_bounds__(256) void attn_win(WArgs a) {
  __shared__ __attribute__((aligned(16))) int8_t Ks[TB][D + 8];
  __shared__ __attribute__((aligned(16))) int8_t Vs[D][TB + 8];
  __shared__ float kss[TB / 16];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int qt = blockIdx.x, h = blockIdx.y, g = h / GQ; const long qrel = (long)qt * TB + wave * 16 + col, qi = (long)a.qt0 * TB + qrel;
  const float LOG2E = 1.4426950408889634f, U8OFF = 7.99435343685886f;  // log2(255)
  const int* lst = a.list + (long)qt * a.lstride; const int nk = a.lstride ? a.cnt[qt] : a.ncommon;
  v2i qf[8]; const float qs = a.sq[qi * HQ + h] * a.scale * LOG2E;
  for (int ks = 0; ks < 8; ++ks) qf[ks] = *(const v2i*)(a.q8 + (qi * HQ + h) * D + ks * 16 + half * 8);
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m_run = -INFINITY, d_run = 0.0f;
  constexpr int BIAS_BITS = 0x4B400000; constexpr float BIAS_F = 12582912.0f; float o_bias = 0.0f; int it = 0;
  for (int j = 0; j < nk; ++j) { const int kt = lst[j], nv = a.nvalid[kt]; const long tg = (long)kt * HKV + g;
    const int8_t* kb = a.k8 + tg * (TB * D); const int8_t* vb = a.vt8 + tg * (D * TB); const float* kscb = a.ksc + tg * 8;
    aq8::lds_bar();
    for (int c8 = 0; c8 < 8; ++c8) { const int c = tid + c8 * 256; *(v2i*)&Ks[c / 16][(c % 16) * 8] = *(const v2i*)(kb + c * 8); *(v2i*)&Vs[c / 16][(c % 16) * 8] = *(const v2i*)(vb + c * 8); }
    if (tid < TB / 16) kss[tid] = kscb[tid];
    aq8::lds_bar();
    v8i st[8];
    for (int kt8 = 0; kt8 < 8; ++kt8) { for (int i = 0; i < 8; ++i) st[kt8][i] = BIAS_BITS; for (int ks = 0; ks < 8; ++ks) st[kt8] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Ks[kt8 * 16 + col][ks * 16 + half * 8], true, qf[ks], st[kt8], false);
      __builtin_amdgcn_sched_barrier(0); }
    float tsk[8]; for (int kt8 = 0; kt8 < 8; ++kt8) tsk[kt8] = kss[kt8] * qs;
    const bool part = nv < TB;   // uniform over the workgroup
    float tile_m = -INFINITY;
    if (__builtin_expect(part, 0)) {   // phantom keys: lowest representable score; a group made only of phantoms gets scale 1 so that it stays lowest
      for (int kt8 = 0; kt8 < 8; ++kt8) { if (kt8 * 16 >= nv) tsk[kt8] = 1.0f; for (int i = 0; i < 8; ++i) if (kt8 * 16 + half * 8 + i >= nv) st[kt8][i] = BIAS_BITS - 4000000; } }
    for (int kt8 = 0; kt8 < 8; ++kt8) { int km = st[kt8][0]; for (int i = 1; i < 8; ++i) km = max(km, st[kt8][i]); tile_m = fmaxf(tile_m, (__int_as_float(km) - BIAS_F) * tsk[kt8]); }
    tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 16, 32)) - U8OFF;
    const bool upd = tile_m > m_run; const float next_m = upd ? tile_m + 8.0f : m_run;
    if (__any(upd)) { const float os = __builtin_amdgcn_exp2f(m_run - next_m); d_run *= os; o_bias *= os; for (int t = 0; t < 8; ++t) o[t] *= os; }
    const float tscale = __builtin_amdgcn_exp2f(tile_m - next_m); m_run = next_m;
    v2i pf[8]; unsigned tsum = 0;
    for (int kt8 = 0; kt8 < 8; ++kt8) { unsigned lo = 0, hi = 0; const float c = fmaf(-BIAS_F, tsk[kt8], -tile_m);
      for (int i = 0; i < 8; ++i) { const float p = __builtin_amdgcn_exp2f(fmaf(__int_as_float(st[kt8][i]), tsk[kt8], c)); if (i < 4) lo = __builtin_amdgcn_cvt_pk_u8_f32(p, i, lo); else hi = __builtin_amdgcn_cvt_pk_u8_f32(p, i - 4, hi); }
      if (__builtin_expect(part, 0)) { unsigned ml = 0, mh = 0; for (int i = 0; i < 8; ++i) if (kt8 * 16 + half * 8 + i < nv) { if (i < 4) ml |= 0xFFu << (8 * i); else mh |= 0xFFu << (8 * (i - 4)); } lo &= ml; hi &= mh; }   // phantom keys carry no weight
      pf[kt8] = v2i{(int)lo, (int)hi}; tsum = __builtin_amdgcn_sad_u8(hi, 0, __builtin_amdgcn_sad_u8(lo, 0, tsum)); }
    float ts = (float)tsum; ts += __shfl_xor(ts, 16, 32); d_run += ts * tscale;
    for (int dt = 0; dt < 8; ++dt) { v8i acc; for (int i = 0; i < 8; ++i) acc[i] = BIAS_BITS;
      for (int kt8 = 0; kt8 < 8; ++kt8) acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *(const v2i*)&Vs[dt * 16 + col][kt8 * 16 + half * 8], false, pf[kt8], acc, false);
      for (int i = 0; i < 8; ++i) o[dt][i] = fmaf(__int_as_float(acc[i]), tscale, o[dt][i]);
      __builtin_amdgcn_sched_barrier(0); }
    o_bias = fmaf(BIAS_F, tscale, o_bias);
    if ((++it & 7) == 0) { for (int t = 0; t < 8; ++t) o[t] -= o_bias; o_bias = 0.0f; }
  }
  for (int t = 0; t < 8; ++t) o[t] -= o_bias;
  if (PART) { float* pb = a.po + (qrel * HQ + h) * D; for (int dt = 0; dt < 8; ++dt) *(v8f*)(pb + dt * 16 + half * 8) = o[dt]; if (half == 0) { a.pm[qrel * HQ + h] = m_run; a.pd[qrel * HQ + h] = d_run; } }
  else { const float inv = 1.0f / (d_run * 127.0f); __bf16* ob = a.o + qi * HID + h * D; const unsigned* vmp = a.vmax + g * D;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv * __uint_as_float(vmp[dt * 16 + half * 8 + i])); *(v8bf*)(ob + dt * 16 + half * 8) = r; } }
}

// x [rows][K] bf16 (row stride ld, K = 10920) -> q [rows/128][G*4][128][64] in natural column order (columns >= K are zero),
// xs [rows][G]. One wave per row; a lane owns 8 consecutive columns of each 256-column group, i.e. two Hadamard-4 groups.
__global__ void g4_rotq(const __bf16* x, long ld, int8_t* q, float* xs, int rows, int K, int G) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; if (row >= rows) return;
  const __bf16* xr = x + (long)row * ld;
  for (int g = 0; g < G; ++g) { const int k0 = g * 256 + l * 8; float t[8];
    if (k0 < K) { const v8bf in = *(const v8bf*)(xr + k0); for (int i = 0; i < 8; ++i) t[i] = (float)in[i]; } else for (int i = 0; i < 8; ++i) t[i] = 0.0f;
    float am = 0.0f;
    for (int u = 0; u < 8; u += 4) { const float a = t[u], b = t[u + 1], c = t[u + 2], d = t[u + 3]; t[u] = 0.5f * (a + b + c - d); t[u + 1] = 0.5f * (a + b - c + d); t[u + 2] = 0.5f * (a - b + c + d); t[u + 3] = 0.5f * (-a + b + c + d); }
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(t[i])); for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
    const float sc = fmaxf(am / 127.0f, 1e-30f), inv = 1.0f / sc; unsigned plo = 0, phi = 0;
    for (int i = 0; i < 8; ++i) { const float u = fmaf(t[i], inv, 128.0f); if (i < 4) plo = __builtin_amdgcn_cvt_pk_u8_f32(u, i, plo); else phi = __builtin_amdgcn_cvt_pk_u8_f32(u, i - 4, phi); }
    plo ^= 0x80808080u; phi ^= 0x80808080u;
    *(v2i*)(q + (((long)(row / TB) * (G * 4) + g * 4 + l / 8) * TB + row % TB) * 64 + (l % 8) * 8) = v2i{(int)plo, (int)phi};
    if (l == 0) xs[(long)row * G + g] = sc; }
}

// final RMSNorm of (x + add): r [rows] = rsqrt(mean((x + add)^2) + eps). One wave per row.
__global__ void post_rms(const float* x, const __bf16* add, float* r, int rows, float eps) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; if (row >= rows) return; float ss = 0.0f;
  for (int g = 0; g < NG; ++g) { const v8f a = *(const v8f*)(x + (long)row * HID + g * 256 + l * 8); const v8bf b = *(const v8bf*)(add + (long)row * HID + g * 256 + l * 8); for (int i = 0; i < 8; ++i) { const float f = a[i] + (float)b[i]; ss += f * f; } }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  if (l == 0) r[row] = 1.0f / sqrtf(ss / (float)HID + eps);
}
// y [rows][48] = r[row] * (x + add) . wf^T, wf [48][4096] = (norm weight + 1) * final linear. One thread per output value.
__global__ void post_proj(const float* x, const __bf16* add, const float* wf, const float* r, float* y, int rows) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x, row = idx / 48; if (row >= rows) return; const int c = (int)(idx % 48); v8f acc = v8f{};
  for (int k = 0; k < HID; k += 8) { const v8f a = *(const v8f*)(x + row * HID + k); const v8bf b = *(const v8bf*)(add + row * HID + k); const v8f w = *(const v8f*)(wf + (long)c * HID + k); for (int e = 0; e < 8; ++e) acc[e] = fmaf(a[e] + (float)b[e], w[e], acc[e]); }
  float s = 0.0f; for (int e = 0; e < 8; ++e) s += acc[e]; y[row * 48 + c] = s * r[row];
}
}  // namespace rk
