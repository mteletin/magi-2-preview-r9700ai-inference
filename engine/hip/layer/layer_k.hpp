// MAGI-2 layer glue kernels for gfx1201 (everything that is not attention, a W8A8 linear or the routed experts).
// Residual state: x [T][4][3072] bf16 (four hyper-connection streams per token); updates are accumulated in fp32 and rounded once.
//   row_rms         r[t] = rsqrt(mean(x[t]^2) + eps) over a whole row
//   smalln_gemm     C[T][N<=64] fp32 = rscale[t] * X[T][K](bf16) . W[N][K]^T with W given as P bf16 parts (fp32 = hi+mid+lo, exact products):
//                   hyper-connection logits (K=12288, N=24; the RMSNorm gain is folded into W), attention gates (K=3072, N=24), final projections
//   mhc_coeff       logits -> stream weights: sigmoid (pre), 2*sigmoid (post), 20-iteration Sinkhorn on the 4x4 mixing matrix
//   branch_in_norm  branch input = sum_s pre_s * stream_s, then RMSNorm with the (weight+1) gain of the token's modality -> bf16
//   mhc_connect     stream_i <- sum_j res_ij stream_j + post_i * branch_out   (in place)
//   qk_norm_rope    per-head RMSNorm of q and k, partial split-half RoPE on the first 96 of 128 dims -> bf16
//   swiglu_il       interleaved [gate, linear] pairs -> SwiGLU7
//   pre_adapter     fp32 embedding of latents / text into the 12288-wide stream, time embedding in the first 64 channels
#pragma once
#include "../gemm/gemm_i8_k.hpp"
#include "../gemm/moe_i8_k.hpp"
#include "../attn/attn_q8_k.hpp"
namespace lk {
using g8::lds_barrier; using g8::wmma_bf16; using g8::f2bf;
typedef float v4f __attribute__((ext_vector_type(4)));
constexpr int HID = 3072, STREAMS = 4, WIDTH = HID * STREAMS;
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ int modality(int t, int nmod, int n0, int n1) { return nmod == 1 ? 0 : (t < n0 ? 0 : (t < n0 + n1 ? 1 : 2)); }

__global__ void row_rms(const __bf16* x, long ldx, float* r, int T, int K, float eps) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; if (row >= T) return;
  const __bf16* p = x + (long)row * ldx + l * 8; float s = 0.0f;
  for (int c = 0; c < K / 256; ++c) { const v8bf v = *(const v8bf*)(p + c * 256); for (int i = 0; i < 8; ++i) { const float f = (float)v[i]; s += f * f; } }
  for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o, 32);
  if (l == 0) r[row] = 1.0f / sqrtf(s / (float)K + eps);
}

constexpr int SN_TM = 2, SN_WM = 4, SN_BMR = SN_WM * SN_TM * 16 /*128*/, SN_TN = 4, SN_NTH = SN_WM * 32 /*128*/, SN_KE = 64, SN_CX = SN_BMR * 8 / SN_NTH /*8*/, SN_MAXP = 3;
// w: [K/64][P][64 rows (n, zero padded)][64] bf16
__global__ __launch_bounds__(SN_NTH) void smalln_gemm(const __bf16* x, long ldx, const __bf16* w, int P, const float* rscale, float* c, long ldc, int T, int N, int K) {
  __shared__ __attribute__((aligned(16))) __bf16 Xs[SN_BMR][SN_KE + 4];
  __shared__ __attribute__((aligned(16))) __bf16 Ws[SN_MAXP][64][SN_KE + 4];
  const int tid = threadIdx.x, wm = tid / 32, l = tid % 32, col = l % 16, half = l / 16, m0 = blockIdx.x * SN_BMR, nkb = K / SN_KE;
  v8bf px[SN_CX], pw[SN_MAXP * 4];
  auto load = [&](int kb) {
    for (int j = 0; j < SN_CX; ++j) { const int ch = tid + j * SN_NTH, r = ch / 8; if (m0 + r < T) px[j] = *(const v8bf*)(x + (long)(m0 + r) * ldx + kb * SN_KE + (ch % 8) * 8); else for (int i = 0; i < 8; ++i) px[j][i] = (__bf16)0.0f; }
    for (int p = 0; p < P; ++p) for (int j = 0; j < 4; ++j) pw[p * 4 + j] = *(const v8bf*)(w + ((long)(kb * P + p) * 64) * SN_KE + (long)(tid + j * SN_NTH) * 8); };
  v8f acc[SN_TN][SN_TM]; for (int j = 0; j < SN_TN; ++j) for (int i = 0; i < SN_TM; ++i) acc[j][i] = v8f{};
  load(0);
  for (int kb = 0; kb < nkb; ++kb) {
    lds_barrier();
    for (int j = 0; j < SN_CX; ++j) { const int ch = tid + j * SN_NTH; *(v8bf*)&Xs[ch / 8][(ch % 8) * 8] = px[j]; }
    for (int p = 0; p < P; ++p) for (int j = 0; j < 4; ++j) { const int ch = tid + j * SN_NTH; *(v8bf*)&Ws[p][ch / 8][(ch % 8) * 8] = pw[p * 4 + j]; }
    lds_barrier();
    if (kb + 1 < nkb) load(kb + 1);
    for (int p = 0; p < P; ++p) for (int ks = 0; ks < SN_KE / 16; ++ks) { v8bf xf[SN_TM], wf[SN_TN];
      for (int i = 0; i < SN_TM; ++i) xf[i] = *(const v8bf*)&Xs[(wm * SN_TM + i) * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < SN_TN; ++j) wf[j] = *(const v8bf*)&Ws[p][j * 16 + col][ks * 16 + half * 8];
      for (int j = 0; j < SN_TN; ++j) for (int i = 0; i < SN_TM; ++i) acc[j][i] = wmma_bf16(wf[j], xf[i], acc[j][i]); }
  }
  for (int i = 0; i < SN_TM; ++i) { const int m = m0 + (wm * SN_TM + i) * 16 + col; if (m >= T) continue; const float rs = rscale ? rscale[m] : 1.0f;
    for (int j = 0; j < SN_TN; ++j) { const int nb = j * 16 + half * 8; if (nb >= N) continue; v8f o; for (int e = 0; e < 8; ++e) o[e] = acc[j][i][e] * rs; *(v8f*)(c + (long)m * ldc + nb) = o; } }
}

// par: [0] alpha_pre, [1] alpha_post, [2] alpha_res, [3..7) bias_pre, [7..11) bias_post, [11..27) bias_res. coef [24]: pre[4], post[4], res[16]
// g: the 24 logits of one token (already scaled by the row's 1/rms)
__device__ __forceinline__ void coef_from_logits(const float* g, const float* par, float* o) { const float ms = 0.009021097956087902f;  // 1/sqrt(12288)
  for (int s = 0; s < 4; ++s) { o[s] = sigm(par[0] * ms * g[s] + par[3 + s]); o[4 + s] = 2.0f * sigm(par[1] * ms * g[4 + s] + par[7 + s]); }
  float M[16], mx = -INFINITY; for (int i = 0; i < 16; ++i) { M[i] = par[2] * ms * g[8 + i] + par[11 + i]; mx = fmaxf(mx, M[i]); }
  for (int i = 0; i < 16; ++i) M[i] = __expf(M[i] - mx);
  for (int it = 0; it < 20; ++it) {
    for (int j = 0; j < 4; ++j) { const float cs = M[j] + M[4 + j] + M[8 + j] + M[12 + j] + 1e-12f; for (int i = 0; i < 4; ++i) M[i * 4 + j] /= cs; }
    for (int i = 0; i < 4; ++i) { const float rs = M[i * 4] + M[i * 4 + 1] + M[i * 4 + 2] + M[i * 4 + 3] + 1e-12f; for (int j = 0; j < 4; ++j) M[i * 4 + j] /= rs; } }
  for (int i = 0; i < 16; ++i) o[8 + i] = M[i];
}
__global__ void mhc_coeff(const float* lg, const float* par, float* coef, int T) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= T) return; float g[24], o[24]; for (int c = 0; c < 24; ++c) g[c] = lg[(long)t * 24 + c];
  coef_from_logits(g, par, o); for (int c = 0; c < 24; ++c) coef[(long)t * 24 + c] = o[c];
}

// wn1: [nmod][3072] = norm weight + 1
__global__ void branch_in_norm(const __bf16* x, const float* coef, const float* wn1, __bf16* xn, int T, int nmod, int n0, int n1, float eps) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; if (row >= T) return;
  const v4f w = *(const v4f*)(coef + (long)row * 24); const __bf16* xr = x + (long)row * WIDTH + l * 8; v8f b[12]; float ss = 0.0f;
  for (int c = 0; c < 12; ++c) { v8f a = v8f{}; for (int s = 0; s < STREAMS; ++s) { const v8bf v = *(const v8bf*)(xr + s * HID + c * 256); for (int i = 0; i < 8; ++i) a[i] += w[s] * (float)v[i]; } b[c] = a; for (int i = 0; i < 8; ++i) ss += a[i] * a[i]; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float r = 1.0f / sqrtf(ss / (float)HID + eps); const float* wv = wn1 + (long)modality(row, nmod, n0, n1) * HID + l * 8;
  for (int c = 0; c < 12; ++c) { const v8f g = *(const v8f*)(wv + c * 256); v8bf o; for (int i = 0; i < 8; ++i) o[i] = (__bf16)(b[c][i] * r * g[i]); *(v8bf*)(xn + (long)row * HID + c * 256 + l * 8) = o; }
}

__global__ void mhc_connect(__bf16* x, const __bf16* bout, const float* coef, int T) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; if (row >= T) return;
  const float* cf = coef + (long)row * 24; float post[4], res[16]; for (int s = 0; s < 4; ++s) post[s] = cf[4 + s]; for (int i = 0; i < 16; ++i) res[i] = cf[8 + i];
  __bf16* xr = x + (long)row * WIDTH + l * 8; const __bf16* br = bout + (long)row * HID + l * 8;
  for (int c = 0; c < 12; ++c) { v8bf xs[4]; for (int j = 0; j < 4; ++j) xs[j] = *(const v8bf*)(xr + j * HID + c * 256); const v8bf bo = *(const v8bf*)(br + c * 256);
    for (int i = 0; i < 4; ++i) { v8f o; for (int e = 0; e < 8; ++e) { float a = 0.0f; for (int j = 0; j < 4; ++j) a += res[i * 4 + j] * (float)xs[j][e]; o[e] = a + post[i] * (float)bo[e]; } *(v8bf*)(xr + i * HID + c * 256) = f2bf(o); } }
}

// qn1 / kn1: [nmod][128] = norm weight + 1; rcos / rsin: [T][48]. One wave per (token, q|k, head).
__global__ void qk_norm_rope(const __bf16* qkv, const float* qn1, const float* kn1, const float* rcos, const float* rsin, __bf16* qo, __bf16* ko, int T, int nmod, int n0, int n1, float eps) {
  const long wv = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; const int l = threadIdx.x % 32; const long tok = wv / 48; if (tok >= T) return; const int rem = (int)(wv % 48), which = rem / 24, h = rem % 24;
  const v4bf v = *(const v4bf*)(qkv + tok * (3 * HID) + which * HID + h * 128 + l * 4); float t[4], ss = 0.0f; for (int i = 0; i < 4; ++i) { t[i] = (float)v[i]; ss += t[i] * t[i]; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float r = 1.0f / sqrtf(ss / 128.0f + eps); const float* g = (which ? kn1 : qn1) + (long)modality((int)tok, nmod, n0, n1) * 128 + l * 4; for (int i = 0; i < 4; ++i) t[i] *= r * g[i];
  const int lp = l < 12 ? l + 12 : (l < 24 ? l - 12 : l); const int f0 = (l % 12) * 4; const float* cp = rcos + tok * 48 + f0; const float* sp = rsin + tok * 48 + f0; v4bf o;
  for (int i = 0; i < 4; ++i) { const float other = __shfl(t[i], lp, 32); float y = t[i]; if (l < 12) y = t[i] * cp[i] - other * sp[i]; else if (l < 24) y = t[i] * cp[i] + other * sp[i]; o[i] = (__bf16)y; }
  *(v4bf*)((which ? ko : qo) + tok * HID + h * 128 + l * 4) = o;
}

__global__ void swiglu_il(const __bf16* in, long ldi, __bf16* out, long ldo, int T, int S) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x, per = S / 8, t = idx / per; if (t >= T) return; const int c = (int)(idx % per);
  const v8bf a = *(const v8bf*)(in + t * ldi + c * 16), b = *(const v8bf*)(in + t * ldi + c * 16 + 8); v8bf o;
  for (int i = 0; i < 4; ++i) { o[i] = (__bf16)moe8::swiglu7((float)a[2 * i], (float)a[2 * i + 1]); o[4 + i] = (__bf16)moe8::swiglu7((float)b[2 * i], (float)b[2 * i + 1]); }
  *(v8bf*)(out + t * ldo + c * 8) = o;
}

// in [Tm][K] fp32, wt [K][12288] fp32 (transposed weight), temb [64] replaces the first 64 channels. h rows start at the caller's offset.
__global__ void pre_adapter(const float* in, const float* wt, const float* bias, const float* temb, __bf16* h, int Tm, int K) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x, t = idx / (WIDTH / 8); if (t >= Tm) return; const int nb = (int)(idx % (WIDTH / 8)) * 8;
  v8f acc = *(const v8f*)(bias + nb); const float* xr = in + t * K;
  for (int k = 0; k < K; ++k) { const float xv = xr[k]; const v8f w = *(const v8f*)(wt + (long)k * WIDTH + nb); for (int e = 0; e < 8; ++e) acc[e] += xv * w[e]; }
  if (nb < 64) acc = *(const v8f*)(temb + nb);
  v8bf o; for (int e = 0; e < 8; ++e) o[e] = (__bf16)acc[e]; *(v8bf*)(h + t * WIDTH + nb) = o;
}

// ---------------------------------------------------------------------------------------------------------------------------
// v2: fused sweeps. Every kernel above runs at the memory bandwidth of the card (row_rms reads the 1.4 GB stream state of a
// 57,651-token clip in 2.3 ms = 620 GB/s), so the only way to make the glue cheaper is to touch the state fewer times.
//   v1 per branch: row_rms (read) + logits (read) + branch input (read) + connect (read + write) = 5 passes
//   v2 per branch: mhc_step (read + write) + bin_rotq8 (read)                                     = 3 passes

// mhc_step: [connect the previous branch] + row rms + mHC logits of the NEXT branch + its coefficients, one sweep over the state.
//   x [T][4][3072] in/out. bout [T][3072] (nullptr: no connect, x is only read) with the previous branch's post/res taken from coef.
//   phi: next branch's weights with the RMSNorm gain folded in, [48 channel blocks][P parts][4 streams][24][64] bf16
//        (fp32 weight = sum of the parts; 2 parts reproduce fp32 to 1e-7, 1 part costs as much noise as the bf16 state itself: C058).
//   coef [T][24] is overwritten with the next branch's coefficients (a row belongs to one workgroup: read at entry, written at exit).
//   rms (optional) [T]: 1/rms of the updated state rows.
// Workgroup = 64 rows x 8 waves. Per 64-channel block: every thread mixes one 8-channel chunk of two rows (4 streams), writes it
// back, parks it in LDS; then the 8 waves (4 row tiles x 2 output tiles) run the bf16 WMMAs of that block against the phi tile.
constexpr int MS_BM = 64, MS_NTH = 256, MS_KE = 64, MS_NO = 24;
template <int P>
__global__ __launch_bounds__(MS_NTH) void mhc_step(__bf16* x, const __bf16* bout, float* coef, const __bf16* phi, const float* par, float* rms, int T, float eps) {
  __shared__ __attribute__((aligned(16))) __bf16 Xs[MS_BM][4][MS_KE + 4];
  __shared__ __attribute__((aligned(16))) __bf16 Ws[P][4][MS_NO][MS_KE + 4];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % 4, wn = wave / 4, c8 = tid % 8;
  const int m0 = blockIdx.x * MS_BM; const bool mix = bout != nullptr;
  int row[2]; bool rv[2]; float post[2][4], res[2][16], ss[2] = {0.0f, 0.0f};
  for (int u = 0; u < 2; ++u) { row[u] = m0 + tid / 8 + u * 32; rv[u] = row[u] < T; const bool ld = mix && rv[u];
    for (int k = 0; k < 4; ++k) post[u][k] = ld ? coef[(long)row[u] * 24 + 4 + k] : 0.0f; for (int k = 0; k < 16; ++k) res[u][k] = ld ? coef[(long)row[u] * 24 + 8 + k] : 0.0f; }
  v8bf px[2][4], pb[2], pw[3 * P];
  auto load = [&](int cb) {
    for (int u = 0; u < 2; ++u) { for (int k = 0; k < 4; ++k) { if (rv[u]) px[u][k] = *(const v8bf*)(x + (long)row[u] * WIDTH + k * HID + cb * MS_KE + c8 * 8); else for (int e = 0; e < 8; ++e) px[u][k][e] = (__bf16)0.0f; }
      if (mix && rv[u]) pb[u] = *(const v8bf*)(bout + (long)row[u] * HID + cb * MS_KE + c8 * 8); else for (int e = 0; e < 8; ++e) pb[u][e] = (__bf16)0.0f; }
    for (int j = 0; j < 3 * P; ++j) pw[j] = *(const v8bf*)(phi + (long)cb * (P * 4 * MS_NO * MS_KE) + (long)(tid + j * MS_NTH) * 8); };
  v8f acc = v8f{};
  load(0);
  for (int cb = 0; cb < HID / MS_KE; ++cb) {
    v8bf nx[2][4];
    for (int u = 0; u < 2; ++u) {
      if (mix) { v8f xf[4], bf; for (int j = 0; j < 4; ++j) for (int e = 0; e < 8; ++e) xf[j][e] = (float)px[u][j][e]; for (int e = 0; e < 8; ++e) bf[e] = (float)pb[u][e];
        for (int i = 0; i < 4; ++i) { v8f o; for (int e = 0; e < 8; ++e) { float a = 0.0f; for (int j = 0; j < 4; ++j) a += res[u][i * 4 + j] * xf[j][e]; o[e] = a + post[u][i] * bf[e]; } nx[u][i] = f2bf(o); }
        if (rv[u]) for (int i = 0; i < 4; ++i) *(v8bf*)(x + (long)row[u] * WIDTH + i * HID + cb * MS_KE + c8 * 8) = nx[u][i]; }
      else for (int i = 0; i < 4; ++i) nx[u][i] = px[u][i];
      for (int i = 0; i < 4; ++i) for (int e = 0; e < 8; ++e) { const float f = (float)nx[u][i][e]; ss[u] += f * f; } }
    lds_barrier();
    for (int u = 0; u < 2; ++u) for (int i = 0; i < 4; ++i) *(v8bf*)&Xs[tid / 8 + u * 32][i][c8 * 8] = nx[u][i];
    for (int j = 0; j < 3 * P; ++j) { const int idx = (tid + j * MS_NTH) * 8, k = idx % MS_KE, n = (idx / MS_KE) % MS_NO, st = (idx / (MS_KE * MS_NO)) % 4, pp = idx / (MS_KE * MS_NO * 4); *(v8bf*)&Ws[pp][st][n][k] = pw[j]; }
    lds_barrier();
    if (cb + 1 < HID / MS_KE) load(cb + 1);
    const int nr = min(wn * 16 + col, MS_NO - 1);   // output rows 24..31 of the second tile do not exist: lanes repeat row 23, never stored
    for (int pp = 0; pp < P; ++pp) for (int st = 0; st < 4; ++st) for (int ks = 0; ks < MS_KE / 16; ++ks)
      acc = wmma_bf16(*(const v8bf*)&Ws[pp][st][nr][ks * 16 + half * 8], *(const v8bf*)&Xs[wm * 16 + col][st][ks * 16 + half * 8], acc);
  }
  lds_barrier();
  float* Lg = (float*)&Xs[0][0][0]; float* Ss = Lg + MS_BM * 32;   // Xs is free now: logits [64][32] and row sums of squares [64]
  if (wn * 16 + half * 8 < MS_NO) *(v8f*)(Lg + (wm * 16 + col) * 32 + wn * 16 + half * 8) = acc;
  for (int u = 0; u < 2; ++u) { float sv = ss[u]; sv += __shfl_xor(sv, 1, 32); sv += __shfl_xor(sv, 2, 32); sv += __shfl_xor(sv, 4, 32); if (c8 == 0) Ss[tid / 8 + u * 32] = sv; }
  lds_barrier();
  if (tid < MS_BM && m0 + tid < T) { const float rs = 1.0f / sqrtf(Ss[tid] / (float)WIDTH + eps); if (rms) rms[m0 + tid] = rs;
    float g[24], o[24]; for (int c = 0; c < 24; ++c) g[c] = Lg[tid * 32 + c] * rs; coef_from_logits(g, par, o); for (int c = 0; c < 24; ++c) coef[(long)(m0 + tid) * 24 + c] = o[c]; }
}

// bin_rotq8: branch input (pre-weighted sum of the 4 streams) -> RMSNorm x gain -> [bf16 copy] -> ConvRot rotation -> INT8 with one
// scale per (row, 256-group), tiled for the GEMM. The codes feed EVERY linear that reads the normalised branch input (QKV; split,
// shared fc1, modality fc1; up/gate), so the quantiser runs once per branch. One wave per row.
//   q: [rows/bmr][48][bmr][64] ; xs [rows][12] (GS = 1) or [rows] (GS = 0) ; xn (optional, attention gates need it) bf16 [rows][3072] ; gain [3072] = weight + 1
template <int GS>
__global__ void bin_rotq8(const __bf16* x, const float* coef, const float* gain, int8_t* q, float* xs, __bf16* xn, int T, float eps, int bmr) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32, col = l % 16, half = l / 16; if (row >= T) return;
  const v4f w = *(const v4f*)(coef + (long)row * 24); const int lo = 16 * col + half * 8; const __bf16* xr = x + (long)row * WIDTH + lo; v8f b[12]; float ss = 0.0f;
  for (int g = 0; g < 12; ++g) { v8f a = v8f{}; for (int s = 0; s < STREAMS; ++s) { const v8bf v = *(const v8bf*)(xr + s * HID + g * 256); for (int i = 0; i < 8; ++i) a[i] += w[s] * (float)v[i]; } b[g] = a; for (int i = 0; i < 8; ++i) ss += a[i] * a[i]; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float r = 1.0f / sqrtf(ss / (float)HID + eps); v8bf hf; for (int i = 0; i < 8; ++i) hf[i] = (__bf16)g8::h16(col, half * 8 + i);
  v8f rr[12]; float am = 0.0f, amg[12];
  for (int g = 0; g < 12; ++g) { const v8f gn = *(const v8f*)(gain + g * 256 + lo); v8f t; for (int i = 0; i < 8; ++i) t[i] = b[g][i] * r * gn[i]; const v8bf gf = f2bf(t);
    if (xn) *(v8bf*)(xn + (long)row * HID + g * 256 + lo) = gf;
    const v8f d1 = wmma_bf16(gf, hf, v8f{}); rr[g] = wmma_bf16(hf, f2bf(d1), v8f{});
    float a = 0.0f; for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(rr[g][i]));
    if (GS) { for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32)); amg[g] = a; } else am = fmaxf(am, a); }
  if (!GS) for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  for (int g = 0; g < 12; ++g) { const float sc = fmaxf((GS ? amg[g] : am) / 127.0f, 1e-30f), inv = 1.0f / sc; unsigned plo = 0, phi = 0;
    for (int i = 0; i < 8; ++i) { const float v = fmaf(rr[g][i], inv, 128.0f); if (i < 4) plo = __builtin_amdgcn_cvt_pk_u8_f32(v, i, plo); else phi = __builtin_amdgcn_cvt_pk_u8_f32(v, i - 4, phi); }
    plo ^= 0x80808080u; phi ^= 0x80808080u;
    *(v2i*)(q + ((long)(row / bmr) * 48 + g * 4 + col / 4) * ((long)bmr * 64) + (row % bmr) * 64 + 16 * (col % 4) + half * 8) = v2i{(int)plo, (int)phi};
    if (GS && l == 0) xs[(long)row * 12 + g] = sc; }
  if (!GS && l == 0) xs[row] = fmaxf(am / 127.0f, 1e-30f);
}

// qk_prep_i8: q/k per-head RMSNorm x gain -> RoPE -> Hadamard-128 -> INT8, straight from the QKV projection output. Replaces
// qk_norm_rope + aq8::quant_rows_i8 + aq8::quant_k_g16 (no bf16 Q/K round trip through memory, no bf16 rounding before the rotation).
// One workgroup = 16 tokens of one head (16 waves). Q: one scale per (token, head). K: one scale per 16-key group, as the INT8
// attention kernel expects; keys >= T are written as zeros. Layouts as aq8: q8 [h][T][128], sq [h][T], k8 [h][Spad][128], ksc [h][Spad/16].
// q, k: [T][heads][128] with row stride ld (inside the QKV output; a TP4 rank holds only its own heads' columns).
__global__ void qk_prep_i8(const __bf16* q, const __bf16* k, long ld, const float* qn1, const float* kn1, const float* rcos, const float* rsin, int8_t* q8, float* sq, int8_t* k8, float* ksc, int T, int Spad, int nmod, int n0, int n1, float eps) {
  __shared__ float red[16];
  const int g = blockIdx.x, h = blockIdx.y, w = threadIdx.x / 32, l = threadIdx.x % 32, tok = g * 16 + w; const bool valid = tok < T;
  const int lp = l < 12 ? l + 12 : (l < 24 ? l - 12 : l), f0 = (l % 12) * 4; float v[2][4], am[2];
  for (int which = 0; which < 2; ++which) { float* t = v[which]; float ss = 0.0f;
    if (valid) { const v4bf in = *(const v4bf*)((which ? k : q) + (long)tok * ld + h * 128 + l * 4); for (int i = 0; i < 4; ++i) t[i] = (float)in[i]; } else for (int i = 0; i < 4; ++i) t[i] = 0.0f;
    for (int i = 0; i < 4; ++i) ss += t[i] * t[i]; for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
    const float r = 1.0f / sqrtf(ss / 128.0f + eps); const float* gp = (which ? kn1 : qn1) + (long)modality(valid ? tok : 0, nmod, n0, n1) * 128 + l * 4; for (int i = 0; i < 4; ++i) t[i] *= r * gp[i];
    if (valid) { const float* cp = rcos + (long)tok * 48 + f0; const float* sp = rsin + (long)tok * 48 + f0; float y[4];
      for (int i = 0; i < 4; ++i) { const float other = __shfl(t[i], lp, 32); y[i] = t[i]; if (l < 12) y[i] = t[i] * cp[i] - other * sp[i]; else if (l < 24) y[i] = t[i] * cp[i] + other * sp[i]; }
      for (int i = 0; i < 4; ++i) t[i] = y[i]; }
    aq8::fwht128(t, l);
    float a = 0.0f; for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(t[i])); for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32)); am[which] = a; }
  if (l == 0) red[w] = am[1]; __syncthreads();
  float gm = 0.0f; for (int i = 0; i < 16; ++i) gm = fmaxf(gm, red[i]);
  const float s_q = fmaxf(am[0] / 127.0f, 1e-30f), s_k = fmaxf(gm / 127.0f, 1e-30f), iq = 1.0f / s_q, ik = 1.0f / s_k; unsigned pq = 0, pk = 0;
  for (int i = 0; i < 4; ++i) { pq = __builtin_amdgcn_cvt_pk_u8_f32(fmaf(v[0][i], iq, 128.0f), i, pq); pk = __builtin_amdgcn_cvt_pk_u8_f32(fmaf(v[1][i], ik, 128.0f), i, pk); }
  if (valid) { *(unsigned*)(q8 + ((long)h * T + tok) * 128 + l * 4) = pq ^ 0x80808080u; if (l == 0) sq[(long)h * T + tok] = s_q; }
  *(unsigned*)(k8 + ((long)h * Spad + tok) * 128 + l * 4) = pk ^ 0x80808080u;
  if (threadIdx.x == 0) ksc[(long)h * (Spad / 16) + g] = s_k;
}
}  // namespace lk
