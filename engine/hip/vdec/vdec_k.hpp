// MAGI-2 turbo video decoder: kernels for gfx1201. Tensors are channel-last bf16 [F][H][W][C] (C a multiple of 8).
//   conv      direct convolution on the bf16 matrix cores (no im2col buffer): 3x3x3, 3x3, 3x1x1 or 1x1x1 taps, zero padding in
//             space, edge-frame repetition in time; options: input read through a nearest 2x upsampling (the 3x3 convolution after
//             an upsampler), output channels split into two interleaved frames (the time-doubling convolution), residual added in
//             the epilogue (also in place over the residual)
//   norm_act  per voxel: x * rsqrt(mean_c(x^2) + eps), rounded to bf16, then SiLU / ReLU / nothing, rounded again (may be in place)
//   to_rgb8   the 12 output channels (stored 16 wide) -> 2x2 unpatchify -> 8-bit RGB, clamp((v + 1) / 2, 0, 1) * 255 truncated
// Arithmetic mirrors the fork's production path: bf16 weights and activations, fp32 accumulation, one rounding per operation
// (engine/ref/include/mref/turbo_vae.hpp in bf16 mode is the CPU definition).
//
// conv as a GEMM: a workgroup owns BM consecutive output positions along x of one (frame, row) and BN output channels. For every
// (dt, dy, 64-channel block) it loads the BM + 2 input voxels of that row segment into LDS once; the three dx taps read it at
// shifted rows, each against its own [BN][64] weight tile. C^T = W . X^T: a lane owns one output position and 8 consecutive channels.
#pragma once
#include "../gemm/gemm_i8_k.hpp"
namespace vd {
using g8::f2bf; using g8::lds_barrier; using g8::wmma_bf16;
constexpr int KE = 64;
struct CArgs { const __bf16* x; const __bf16* w; const float* bias; __bf16* y; const __bf16* res;
  int Fi, Hi, Wi, Cin;   // input tensor
  int F, H, W, Cout;     // output grid: F = Fi; H, W = 2 x input when up
  int kt, ky, kx, up;    // taps per axis (1 or 3); up: the input is read through a nearest 2x upsampling in space
  int ti, drop; };       // ti: channels [0, Cout/2) go to frame 2f - drop, [Cout/2, Cout) to frame 2f + 1 - drop of y [..][H][W][Cout/2]
// weights: [ceil(Cout / BN)][unit][BN][64], unit = ((dt * ky + dy) * ncb + cb) * kx + dx, ncb = ceil(Cin / 64); rows beyond Cout and
// channels beyond Cin are zero. bias [Cout rounded up to 8].
template <int TM, int TN, int WM, int WN>
__global__ __launch_bounds__(WM * WN * 32) void conv(CArgs a) {
  constexpr int BM = WM * TM * 16, BN = WN * TN * 16, NTH = WM * WN * 32;
  __shared__ __attribute__((aligned(16))) __bf16 Xs[BM + 2][KE + 4];
  __shared__ __attribute__((aligned(16))) __bf16 Ws[BN][KE + 4];
  const int tid = threadIdx.x, wave = tid / 32, l = tid % 32, col = l % 16, half = l / 16, wm = wave % WM, wn = wave / WM;
  const int xt = (a.W + BM - 1) / BM, bx = blockIdx.x % xt, bn = blockIdx.x / xt, y = blockIdx.y, f = blockIdx.z, x0 = bx * BM;
  const int ncb = (a.Cin + KE - 1) / KE, pt = a.kt / 2, py = a.ky / 2, px = a.kx / 2, units = a.kt * a.ky * ncb * a.kx;
  const __bf16* wb = a.w + (long)bn * units * (BN * KE);
  v8f acc[TN][TM]; for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = v8f{};
  int u = 0;
  for (int dt = -pt; dt <= pt; ++dt) { const int sf = min(a.Fi - 1, max(0, f + dt));
    for (int dy = -py; dy <= py; ++dy) { const int yy = y + dy; const bool yok = yy >= 0 && yy < a.H; const int sy = a.up ? yy >> 1 : yy;
      const __bf16* xrow = a.x + ((long)sf * a.Hi + sy) * a.Wi * a.Cin;
      for (int cb = 0; cb < ncb; ++cb) { const int nk = min(KE, a.Cin - cb * KE), ns = nk / 16;
        lds_barrier();
        for (int c = tid; c < (BM + 2) * 8; c += NTH) { const int r = c >> 3, q = c & 7, xx = x0 - 1 + r; v8bf v; for (int e = 0; e < 8; ++e) v[e] = (__bf16)0.0f;
          if (yok && xx >= 0 && xx < a.W && q * 8 < nk) v = *(const v8bf*)(xrow + (long)(a.up ? xx >> 1 : xx) * a.Cin + cb * KE + q * 8);
          *(v8bf*)&Xs[r][q * 8] = v; }
        for (int dx = -px; dx <= px; ++dx, ++u) { const __bf16* wu = wb + (long)u * (BN * KE);
          if (dx != -px) lds_barrier();
          for (int c = tid; c < BN * 8; c += NTH) *(v8bf*)&Ws[c >> 3][(c & 7) * 8] = *(const v8bf*)(wu + (long)c * 8);
          lds_barrier();
          for (int ks = 0; ks < ns; ++ks) { v8bf xf[TM], wf[TN];
            for (int i = 0; i < TM; ++i) xf[i] = *(const v8bf*)&Xs[(wm * TM + i) * 16 + col + dx + 1][ks * 16 + half * 8];
            for (int j = 0; j < TN; ++j) wf[j] = *(const v8bf*)&Ws[(wn * TN + j) * 16 + col][ks * 16 + half * 8];
            for (int j = 0; j < TN; ++j) for (int i = 0; i < TM; ++i) acc[j][i] = wmma_bf16(wf[j], xf[i], acc[j][i]); } } } } }
  const int Co = a.ti ? a.Cout / 2 : a.Cout;
  for (int i = 0; i < TM; ++i) { const int xx = x0 + (wm * TM + i) * 16 + col; if (xx >= a.W) continue;
    for (int j = 0; j < TN; ++j) { const int nb = bn * BN + (wn * TN + j) * 16 + half * 8; if (nb >= a.Cout) continue;
      const v8f bv = *(const v8f*)(a.bias + nb); v8f val; for (int e = 0; e < 8; ++e) val[e] = acc[j][i][e] + bv[e];
      v8bf r = f2bf(val); int of = f, cn = nb;
      if (a.ti) { const int s = nb >= Co; of = 2 * f + s - a.drop; cn = nb - s * Co; if (of < 0) continue; }
      const long o = (((long)of * a.H + y) * a.W + xx) * Co + cn;
      if (a.res) { const v8bf rv = *(const v8bf*)(a.res + o); for (int e = 0; e < 8; ++e) val[e] = (float)r[e] + (float)rv[e]; r = f2bf(val); }
      *(v8bf*)(a.y + o) = r; } }
}
template <int TM, int TN, int WM, int WN> struct CCfg { static constexpr int BM = WM * TM * 16, BN = WN * TN * 16, NTH = WM * WN * 32; };
template <int TM, int TN, int WM, int WN>
static void launch_conv(const CArgs& a) { typedef CCfg<TM, TN, WM, WN> C; conv<TM, TN, WM, WN><<<dim3((unsigned)(((a.W + C::BM - 1) / C::BM) * ((a.Cout + C::BN - 1) / C::BN)), (unsigned)a.H, (unsigned)a.F), C::NTH>>>(a); }

// x, y: [vox][C] bf16, C in {64, 128, 256, 512}; act: 0 none, 1 SiLU, 2 ReLU. A wave holds 256 / C voxels (one for C = 256, 512).
__global__ void norm_act(const __bf16* x, __bf16* y, long vox, int C, float eps, int act) {
  const int l = threadIdx.x % 32, lpv = min(32, C / 8), cpl = C / 8 / lpv, vpw = 32 / lpv;
  const long wv = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, v = wv * vpw + l / lpv; if (v >= vox) return;
  const long base = v * C + (long)(l % lpv) * cpl * 8; v8bf a[2]; float ss = 0.0f;
  for (int k = 0; k < cpl; ++k) { a[k] = *(const v8bf*)(x + base + k * 8); for (int e = 0; e < 8; ++e) { const float t = (float)a[k][e]; ss += t * t; } }
  for (int o = lpv >> 1; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float s = 1.0f / sqrtf(ss / (float)C + eps);
  for (int k = 0; k < cpl; ++k) { v8f t; for (int e = 0; e < 8; ++e) t[e] = (float)a[k][e] * s; const v8bf n = f2bf(t);
    if (act) { for (int e = 0; e < 8; ++e) { const float q = (float)n[e]; t[e] = act == 1 ? q / (1.0f + __expf(-q)) : fmaxf(q, 0.0f); } *(v8bf*)(y + base + k * 8) = f2bf(t); } else *(v8bf*)(y + base + k * 8) = n; }
}
// x [F][H][W][16] bf16 (12 used) -> rgb [F][2H][2W][3] uint8. Channel c * 4 + a * 2 + b goes to pixel (2h + b, 2w + a).
__global__ void to_rgb8(const __bf16* x, unsigned char* rgb, int F, int H, int W) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x, n = (long)F * H * W * 4; if (idx >= n) return;   // one thread per output pixel
  const long vox = idx >> 2; const int a = (int)(idx & 1), b = (int)((idx >> 1) & 1); const long f = vox / ((long)H * W); const int h = (int)((vox / W) % H), w = (int)(vox % W);
  unsigned char* p = rgb + (((f * 2 * H + 2 * h + b) * 2 * W) + 2 * w + a) * 3;
  for (int c = 0; c < 3; ++c) { const float v = (float)x[vox * 16 + c * 4 + a * 2 + b]; p[c] = (unsigned char)(fminf(1.0f, fmaxf(0.0f, (v + 1.0f) / 2.0f)) * 255.0f); }
}
}  // namespace vd
