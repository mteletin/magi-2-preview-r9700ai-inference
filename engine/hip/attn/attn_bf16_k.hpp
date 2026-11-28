#pragma once
// MAGI-2 attention, bf16 WMMA flash attention for gfx1201 (RDNA4, wave32). v1: correctness first.
//
// Math per (batch b, head h, query i):  out_i = sum_j softmax_j([s_ij..., sink_h]) v_j   (the sink key has value 0)
//   s_ij = (q_i . k_j) * scale; sink_h is a raw logit (fork: _sink_attention_inputs).
// Formulation (AMD RDNA4 WMMA guide part 1: "swap A and B" so D can feed the next WMMA):
//   S^T(keys x queries) = K(keys x d) * Q^T(d x queries)   -> D layout: lane = query column, 8 consecutive keys per lane
//   O^T(d x queries)   += V^T(d x keys) * P^T(keys x queries) -> P^T is the S^T D registers converted to bf16 (no shuffle)
//   every lane owns one query (l % 16); the two half-waves (l, l^16) hold the two 8-key halves of each 16-key tile.
// Layout assumption (verified at runtime by wmma_probe): gfx12 16x16x16 wave32,
//   A[m][k]: lane l -> m = l%16, k = (l/16)*8 + 0..7 ; B[k][n]: lane l -> n = l%16, k = (l/16)*8 + 0..7
//   D[m][n]: lane l -> n = l%16, m = (l/16)*8 + 0..7
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <chrono>

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
namespace abf {

__device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }

// ---------------------------------------------------------------- layout probe: D = A*B for one 16x16x16 tile
__global__ void wmma_probe(const __bf16* A, const __bf16* B, float* D) {  // A [16][16] row-major (m,k), B [16][16] (k,n), D [16][16] (m,n)
  const int l = threadIdx.x; v8bf a, b; v8f c = {};
  for (int i = 0; i < 8; ++i) { a[i] = A[(l % 16) * 16 + (l / 16) * 8 + i]; b[i] = B[((l / 16) * 8 + i) * 16 + (l % 16)]; }
  c = wmma_bf16(a, b, c);
  for (int i = 0; i < 8; ++i) D[((l / 16) * 8 + i) * 16 + (l % 16)] = c[i];
}

// ---------------------------------------------------------------- flash attention
// Q,K,V: element (b, t, h, d) at base + b*bstride + t*tstride + h*hstride + d ; O likewise (bf16). LSE optional [b][h][t] (natural log).
struct AttnArgs { const __bf16 *q, *k, *v; __bf16* o; float* lse; const float* sink; long bstride, tstride, hstride, obstride, otstride, ohstride; int S; float scale; };
constexpr int BM = 64, BN = 64, D = 128, WAVES = 4;
__global__ __launch_bounds__(WAVES * 32) void attn_fwd_bf16(AttnArgs a) {
  __shared__ __bf16 Ks[BN][D + 8];      // keys x d (row padded against bank conflicts)
  __shared__ __bf16 Vt[D][BN + 8];      // d x keys (transposed V)
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16;
  const int b = blockIdx.z, h = blockIdx.y, q0 = blockIdx.x * BM + wave * 16, qi = q0 + col;
  const float LOG2E = 1.4426950408889634f, sl2 = a.scale * LOG2E;
  const __bf16* qb = a.q + b * a.bstride + h * a.hstride; const __bf16* kb = a.k + b * a.bstride + h * a.hstride; const __bf16* vb = a.v + b * a.bstride + h * a.hstride;
  // Q^T fragments (B operand): column = query qi, k = d = ks*16 + half*8 + 0..7
  v8bf qf[8];
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v8bf*)(qb + (long)qi * a.tstride + ks * 16 + half * 8); else for (int i = 0; i < 8; ++i) qf[ks][i] = (__bf16)0.0f; }
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m = a.sink[h] * LOG2E, lsum = 1.0f;   // sink key: logit sink_h, value 0 -> starts the running max/sum
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    __syncthreads();
    for (int idx = threadIdx.x; idx < BN * (D / 8); idx += WAVES * 32) {  // stage K (row-wise) and V (transposed)
      const int r = idx / (D / 8), c8 = (idx % (D / 8)) * 8, key = k0 + r;
      v8bf kv, vv; if (key < a.S) { kv = *(const v8bf*)(kb + (long)key * a.tstride + c8); vv = *(const v8bf*)(vb + (long)key * a.tstride + c8); } else { for (int i = 0; i < 8; ++i) { kv[i] = (__bf16)0.0f; vv[i] = (__bf16)0.0f; } }
      *(v8bf*)&Ks[r][c8] = kv; for (int i = 0; i < 8; ++i) Vt[c8 + i][r] = vv[i]; }
    __syncthreads();
    // S^T for 4 key tiles of 16
    v8f st[4];
    for (int kt = 0; kt < 4; ++kt) { st[kt] = v8f{}; for (int ks = 0; ks < 8; ++ks) { v8bf kf = *(const v8bf*)&Ks[kt * 16 + col][ks * 16 + half * 8]; st[kt] = wmma_bf16(kf, qf[ks], st[kt]); } }
    // online softmax for this lane's query over its 32 keys (+ the other half-wave's 32)
    float bm = -INFINITY;
    for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) { const int key = k0 + kt * 16 + half * 8 + i; float s = key < a.S ? st[kt][i] * sl2 : -INFINITY; st[kt][i] = s; bm = fmaxf(bm, s); }
    bm = fmaxf(bm, __shfl_xor(bm, 16, 32));
    const float mn = fmaxf(m, bm), alpha = exp2f(m - mn); float ps = 0.0f;
    v8bf pf[4];
    for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) { float p = exp2f(st[kt][i] - mn); __bf16 pb = (__bf16)p; pf[kt][i] = pb; ps += (float)pb; }
    ps += __shfl_xor(ps, 16, 32);
    lsum = lsum * alpha + ps; m = mn;
    for (int t = 0; t < 8; ++t) o[t] *= alpha;
    // O^T(d x q) += V^T(d x keys) * P^T(keys x q): A = Vt tile (row d = dt*16+col, k = keys kt*16 + half*8..), B = pf[kt]
    for (int dt = 0; dt < 8; ++dt) for (int kt = 0; kt < 4; ++kt) { v8bf vf = *(const v8bf*)&Vt[dt * 16 + col][kt * 16 + half * 8]; o[dt] = wmma_bf16(vf, pf[kt], o[dt]); }
  }
  if (qi < a.S) {
    const float inv = 1.0f / lsum; __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * a.ohstride;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[((long)b * gridDim.y + h) * a.S + qi] = (m + log2f(lsum)) / LOG2E;
  }
}


// ---------------------------------------------------------------- v2: Vt precomputed in global ([b][h][d][Spad]), BM=128 (8 waves), register prefetch
struct AttnArgs2 { const __bf16 *q, *k, *vt; __bf16* o; float* lse; const float* sink; long bstride, tstride, hstride, vt_bstride, vt_hstride, obstride, otstride, ohstride; int S, Spad; float scale; };
constexpr int BM2 = 128, WAVES2 = 8, NT2 = WAVES2 * 32;
__global__ __launch_bounds__(NT2) void attn_fwd_bf16_v2(AttnArgs2 a) {
  __shared__ __bf16 Ks[BN][D + 8];
  __shared__ __bf16 Vs[D][BN + 8];
  const int wave = threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16, tid = threadIdx.x;
  const int b = blockIdx.z, h = blockIdx.y, qi = blockIdx.x * BM2 + wave * 16 + col;
  const float LOG2E = 1.4426950408889634f, sl2 = a.scale * LOG2E;
  const __bf16* qb = a.q + b * a.bstride + h * a.hstride; const __bf16* kb = a.k + b * a.bstride + h * a.hstride; const __bf16* vtb = a.vt + b * a.vt_bstride + h * a.vt_hstride;
  v8bf qf[8];
  for (int ks = 0; ks < 8; ++ks) { if (qi < a.S) qf[ks] = *(const v8bf*)(qb + (long)qi * a.tstride + ks * 16 + half * 8); else for (int i = 0; i < 8; ++i) qf[ks][i] = (__bf16)0.0f; }
  v8f o[8]; for (int t = 0; t < 8; ++t) o[t] = v8f{};
  float m = a.sink[h] * LOG2E, lsum = 1.0f;
  // prefetch mapping: K tile = 64 rows x 16 chunks(8 bf16); Vt tile = 128 rows x 8 chunks. 1024 chunks each / 256 threads = 4 each.
  v8bf pk[4], pv[4];
  auto load = [&](int k0) {
    for (int j = 0; j < 4; ++j) { const int c = tid + j * NT2, r = c / 16, c8 = (c % 16) * 8, key = k0 + r;
      if (key < a.S) pk[j] = *(const v8bf*)(kb + (long)key * a.tstride + c8); else for (int i = 0; i < 8; ++i) pk[j][i] = (__bf16)0.0f;
      const int rv = c / 8, cv = (c % 8) * 8; pv[j] = *(const v8bf*)(vtb + (long)rv * a.Spad + k0 + cv); } };
  auto store = [&]() { for (int j = 0; j < 4; ++j) { const int c = tid + j * NT2; *(v8bf*)&Ks[c / 16][(c % 16) * 8] = pk[j]; *(v8bf*)&Vs[c / 8][(c % 8) * 8] = pv[j]; } };
  load(0);
  for (int k0 = 0; k0 < a.S; k0 += BN) {
    __syncthreads(); store(); __syncthreads();
    if (k0 + BN < a.S) load(k0 + BN);   // global loads in flight while computing this block
    v8f st[4];
    for (int kt = 0; kt < 4; ++kt) { st[kt] = v8f{}; for (int ks = 0; ks < 8; ++ks) st[kt] = wmma_bf16(*(const v8bf*)&Ks[kt * 16 + col][ks * 16 + half * 8], qf[ks], st[kt]); }
    float bm = -INFINITY;
    if (k0 + BN <= a.S) { for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) { st[kt][i] *= sl2; bm = fmaxf(bm, st[kt][i]); } }
    else { for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) { const int key = k0 + kt * 16 + half * 8 + i; st[kt][i] = key < a.S ? st[kt][i] * sl2 : -INFINITY; bm = fmaxf(bm, st[kt][i]); } }
    bm = fmaxf(bm, __shfl_xor(bm, 16, 32));
    const float mn = fmaxf(m, bm), alpha = exp2f(m - mn); float ps = 0.0f; v8bf pf[4];
    for (int kt = 0; kt < 4; ++kt) for (int i = 0; i < 8; ++i) { __bf16 pb = (__bf16)exp2f(st[kt][i] - mn); pf[kt][i] = pb; ps += (float)pb; }
    ps += __shfl_xor(ps, 16, 32); lsum = lsum * alpha + ps; m = mn;
    for (int t = 0; t < 8; ++t) o[t] *= alpha;
    for (int dt = 0; dt < 8; ++dt) for (int kt = 0; kt < 4; ++kt) o[dt] = wmma_bf16(*(const v8bf*)&Vs[dt * 16 + col][kt * 16 + half * 8], pf[kt], o[dt]);
  }
  if (qi < a.S) {
    const float inv = 1.0f / lsum; __bf16* ob = a.o + b * a.obstride + (long)qi * a.otstride + h * a.ohstride;
    for (int dt = 0; dt < 8; ++dt) { v8bf r; for (int i = 0; i < 8; ++i) r[i] = (__bf16)(o[dt][i] * inv); *(v8bf*)(ob + dt * 16 + half * 8) = r; }
    if (a.lse && half == 0) a.lse[((long)b * gridDim.y + h) * a.S + qi] = (m + log2f(lsum)) / LOG2E;
  }
}
// V [b][t][h][d] -> Vt [b][h][d][Spad] (zero padded); in the engine this layout is written by the QKV projection epilogue
__global__ void transpose_v(const __bf16* v, __bf16* vt, int S, int Spad, int H, long tstride, long bstride) {
  __shared__ __bf16 tile[64][D + 2];
  const int b = blockIdx.z, h = blockIdx.y, t0 = blockIdx.x * 64;
  for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int r = idx / D, d = idx % D; tile[r][d] = (t0 + r < S) ? v[b * bstride + (long)(t0 + r) * tstride + h * D + d] : (__bf16)0.0f; }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 64 * D; idx += blockDim.x) { const int d = idx / 64, r = idx % 64; vt[(((long)b * H + h) * D + d) * Spad + t0 + r] = tile[r][d]; }
}

// ---------------------------------------------------------------- naive fp32 reference (one thread per query, two passes)
__global__ void attn_ref(AttnArgs a, float* out /*[b][t][h][d]*/, int H) {
  const int qi = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y, b = blockIdx.z; if (qi >= a.S) return;
  const __bf16* qp = a.q + b * a.bstride + (long)qi * a.tstride + h * a.hstride; float q[D]; for (int d = 0; d < D; ++d) q[d] = (float)qp[d];
  float m = a.sink[h];
  for (int j = 0; j < a.S; ++j) { const __bf16* kp = a.k + b * a.bstride + (long)j * a.tstride + h * a.hstride; float s = 0; for (int d = 0; d < D; ++d) s += q[d] * (float)kp[d]; m = fmaxf(m, s * a.scale); }
  float acc[D] = {0}; double den = exp((double)a.sink[h] - m);
  for (int j = 0; j < a.S; ++j) { const __bf16* kp = a.k + b * a.bstride + (long)j * a.tstride + h * a.hstride; float s = 0; for (int d = 0; d < D; ++d) s += q[d] * (float)kp[d];
    const float p = expf(s * a.scale - m); den += p; const __bf16* vp = a.v + b * a.bstride + (long)j * a.tstride + h * a.hstride; for (int d = 0; d < D; ++d) acc[d] += p * (float)vp[d]; }
  for (int d = 0; d < D; ++d) out[(((long)b * a.S + qi) * H + h) * D + d] = (float)(acc[d] / den);
}
}  // namespace abf
