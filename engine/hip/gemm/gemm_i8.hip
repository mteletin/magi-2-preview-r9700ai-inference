// Validation + benchmark of g8::rotq8 and g8::gemm_i8 on REAL MAGI-2 weights (random bf16 activations).
// usage: gemm_i8 <ckpt_dir> <tensor base, e.g. block.layers.20.attention.linear_qkv> <M> [check=1]
#include "gemm_i8_k.hpp"
#include "mref/safetensors.hpp"
#include "mref/hadamard.hpp"
#include "mref/quant.hpp"
#include <random>
#include <string>
using namespace g8;
template <class F> static float time_ms(F f, int reps) { hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1); f(); CHECK(hipDeviceSynchronize()); hipEventRecord(e0); for (int r = 0; r < reps; ++r) f(); hipEventRecord(e1); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms, e0, e1); return ms / reps; }
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: gemm_i8 <ckpt_dir> <tensor base> <M> [check]\n"); return 2; }
  mref::Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); const std::string base = argv[2]; const int M = atoi(argv[3]), check = argc > 4 ? atoi(argv[4]) : 1;
  auto& wt = ck.get(base + ".weight"); auto& st = ck.get(base + ".weight_scale"); const int N = (int)wt.shape[0], K = (int)wt.shape[1]; const int8_t* W = (const int8_t*)wt.data; const float* ws = (const float*)st.data;
  // weights in the transposed-group layout: W'[n][g*256 + 16b + a] = W[n][g*256 + 16a + b]
  std::vector<int8_t> Wp((size_t)N * K); for (int n = 0; n < N; ++n) for (int g = 0; g < K / 256; ++g) for (int a = 0; a < 16; ++a) for (int b = 0; b < 16; ++b) Wp[(size_t)n * K + g * 256 + 16 * b + a] = W[(size_t)n * K + g * 256 + 16 * a + b];
  std::vector<__bf16> hx((size_t)M * K); std::mt19937 rg(3); std::normal_distribution<float> nd(0, 1); for (auto& v : hx) v = (__bf16)nd(rg);
  __bf16 *dx, *dc; int8_t *dq, *dw; float *dxs, *dws;
  CHECK(hipMalloc(&dx, (size_t)M * K * 2)); CHECK(hipMalloc(&dq, (size_t)M * K)); CHECK(hipMalloc(&dxs, (size_t)M * 4 * (K / 256))); CHECK(hipMalloc(&dw, (size_t)N * K)); CHECK(hipMalloc(&dws, (size_t)(N + 8) * 4)); CHECK(hipMalloc(&dc, (size_t)M * N * 2));
  CHECK(hipMemcpy(dx, hx.data(), (size_t)M * K * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dw, Wp.data(), (size_t)N * K, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dws, ws, (size_t)N * 4, hipMemcpyHostToDevice));
  const int G = K / 256; const int reps = getenv("GEMM_REPS") ? atoi(getenv("GEMM_REPS")) : 20;
  // tiled copies for the v3 kernels (variant >= 20): geometry depends on the kernel configuration
  const int variant0 = getenv("GEMM_VARIANT") ? atoi(getenv("GEMM_VARIANT")) : 0; const int tbm = (variant0 == 21 || variant0 == 22 || variant0 == 30) ? 128 : 256, tbn = 256; const bool gs = variant0 >= 30;  // 30+: one activation scale per (row, 256-group)
  const long MT = (long)((M + tbm - 1) / tbm) * tbm, NT = (long)((N + tbn - 1) / tbn) * tbn; int8_t *dqt = nullptr, *dwt = nullptr;
  if (variant0 >= 20) { std::vector<int8_t> Wt((size_t)NT * K, 0); for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) Wt[((size_t)(n / tbn) * (K / 64) + k / 64) * ((size_t)tbn * 64) + (size_t)(n % tbn) * 64 + k % 64] = Wp[(size_t)n * K + k];
    CHECK(hipMalloc(&dwt, Wt.size())); CHECK(hipMemcpy(dwt, Wt.data(), Wt.size(), hipMemcpyHostToDevice)); CHECK(hipMalloc(&dqt, (size_t)MT * K)); CHECK(hipMemset(dqt, 0, (size_t)MT * K)); }
  GemmArgs ga{dq, dw, dxs, dws, dc, M, N, K, N}; GemmArgs gt{dqt, dwt, dxs, dws, dc, M, N, K, N}; const int variant = getenv("GEMM_VARIANT") ? atoi(getenv("GEMM_VARIANT")) : 0;
  auto prep = [&]() { int8_t* qo = variant0 >= 20 ? dqt : dq; const int bm = variant0 >= 20 ? tbm : 0; const int nw = (G + 7) / 8;
    if (gs) { if (G == 12) rotq8<12, 1><<<M, 32>>>(dx, qo, dxs, K, K, bm); else rotq8<8, 1><<<M, nw * 32>>>(dx, qo, dxs, K, K, bm); }
    else if (G == 12) rotq8<12><<<M, 32>>>(dx, qo, dxs, K, K, bm); else rotq8<8><<<M, nw * 32>>>(dx, qo, dxs, K, K, bm); };
  auto gemm = [&]() { switch (variant) { case 1: launch_gemm<4, 4, 4, 4>(ga); break; case 2: launch_gemm<4, 4, 4, 8>(ga); break; case 3: launch_gemm<2, 8, 8, 4>(ga); break; case 4: launch_gemm<2, 4, 4, 4>(ga); break; case 5: launch_gemm<4, 4, 2, 4>(ga); break; case 6: launch_gemm_v2<2, 4, 8, 4, 0>(ga); break; case 7: launch_gemm_v2<2, 4, 4, 4, 0>(ga); break; case 8: launch_gemm_v2<2, 4, 4, 4, 1>(ga); break; case 9: launch_gemm_v2<4, 4, 4, 4, 0>(ga); break; case 10: launch_gemm_v2<4, 4, 2, 4, 1>(ga); break; case 11: launch_gemm_v2<2, 4, 4, 2, 1>(ga); break; case 20: launch_gemm_v3<2, 4, 8, 4, 0>(gt); break; case 21: launch_gemm_v3<2, 4, 4, 4, 0>(gt); break; case 22: launch_gemm_v3<2, 4, 4, 4, 1>(gt); break; case 23: launch_gemm_v3<4, 4, 4, 4, 0>(gt); break; case 24: launch_gemm_v3<4, 4, 4, 4, 0, 0, 1>(gt); break; case 30: launch_gemm_v3<2, 4, 4, 4, 0, 0, 1, 0, 1>(gt); break; case 31: launch_gemm_v3<2, 4, 8, 4, 0, 0, 1, 0, 1>(gt); break; case 32: launch_gemm_v3<4, 2, 4, 8, 0, 0, 1, 0, 1>(gt); break; default: launch_gemm<2, 4, 8, 4>(ga); } };
  static const char* vn3[] = {"v3 TILED 2x4, 8x4 waves (256x256)", "v3 TILED 2x4, 4x4 waves (128x256)", "v3 TILED + double buffer 2x4, 4x4 waves (128x256)", "v3 TILED 4x4, 4x4 waves (256x256)", "v3 TILED 4x4 (256x256), N-blocks innermost"};
  static const char* vn[] = {"2x4 tile, 8x4 waves (256x256)", "4x4 tile, 4x4 waves (256x256)", "4x4 tile, 4x8 waves (256x512)", "2x8 tile, 8x4 waves (256x512)", "2x4 tile, 4x4 waves (128x256)", "4x4 tile, 2x4 waves (128x256)", "v2 preload 2x4, 8x4 waves (256x256)", "v2 preload 2x4, 4x4 waves (128x256)", "v2 preload+double-buffer 2x4, 4x4 waves (128x256)", "v2 preload 4x4, 4x4 waves (256x256)", "v2 preload+double-buffer 4x4, 2x4 waves (128x256)", "v2 preload+double-buffer 2x4, 4x2 waves (128x128)"}; static const char* vng[] = {"GROUP SCALES, v3 TILED 2x4, 4x4 waves (128x256)", "GROUP SCALES, v3 TILED 2x4, 8x4 waves (256x256)", "GROUP SCALES, v3 TILED 4x2, 4x8 waves (256x256)"};
  printf("[%s] ", variant >= 30 ? vng[variant - 30] : (variant >= 20 ? vn3[variant - 20] : vn[variant]));
  prep(); CHECK(hipGetLastError()); gemm(); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
  const float tp = time_ms(prep, reps), tg = time_ms(gemm, reps); const double fl = 2.0 * M * N * (double)K;
  printf("%-40s M=%5d N=%5d K=%5d | rotq8 %6.3f ms | gemm %7.3f ms (%6.1f TOPS) | total %7.3f ms = %6.1f TOPS-eq\n", base.c_str() + 13, M, N, K, tp, tg, fl / tg / 1e9, tp + tg, fl / (tp + tg) / 1e9);
  if (check) { const int R = std::min(M, 32);
    const int GX = gs ? G : 1; std::vector<int8_t> q((size_t)R * K); std::vector<float> xs((size_t)R * GX); std::vector<__bf16> c((size_t)R * N);
    if (variant0 >= 20) { std::vector<int8_t> qt((size_t)tbm * K); CHECK(hipMemcpy(qt.data(), dqt, qt.size(), hipMemcpyDeviceToHost)); for (int r = 0; r < R; ++r) for (int k = 0; k < K; ++k) q[(size_t)r * K + k] = qt[(size_t)(k / 64) * ((size_t)tbm * 64) + (size_t)r * 64 + k % 64]; }
    else CHECK(hipMemcpy(q.data(), dq, q.size(), hipMemcpyDeviceToHost)); CHECK(hipMemcpy(xs.data(), dxs, xs.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(c.data(), dc, c.size() * 2, hipMemcpyDeviceToHost));
    // (a) rotation + quantisation vs fp32 host reference (natural layout -> compare through the transposition)
    std::vector<float> xr((size_t)R * K); for (size_t i = 0; i < xr.size(); ++i) xr[i] = (float)hx[i]; mref::hadamard_rows(xr.data(), R, K, 256);
    std::vector<int8_t> qref((size_t)R * K); std::vector<float> sref((size_t)R * GX); if (gs) mref::quantize_int8_rows(xr.data(), (long)R * G, 256, qref.data(), sref.data()); else mref::quantize_int8_rows(xr.data(), R, K, qref.data(), sref.data());
    long diff = 0, big = 0; double smax = 0; for (int r = 0; r < R; ++r) { for (int g = 0; g < GX; ++g) smax = std::max(smax, (double)std::fabs(xs[(size_t)r * GX + g] / sref[(size_t)r * GX + g] - 1.0f)); for (int g = 0; g < G; ++g) for (int a = 0; a < 16; ++a) for (int b = 0; b < 16; ++b) { const int d = (int)q[(size_t)r * K + g * 256 + 16 * b + a] - qref[(size_t)r * K + g * 256 + 16 * a + b]; diff += d != 0; big += std::abs(d) > 1; } }
    printf("  rotq8 vs fp32 reference: %.3f%% of codes differ (all by 1: %s), max scale deviation %.2e\n", 100.0 * diff / ((double)R * K), big ? "NO" : "yes", smax);
    // (b) GEMM exactness given the GPU's own codes; (c) end-to-end error vs fp32 truth rot(x) . (q*s)^T
    long bad = 0; double dd = 0, rr = 0;
    for (int r = 0; r < R; ++r) for (int n = 0; n < N; ++n) { int32_t acc = 0; double tr = 0; float fa = 0.0f; const int8_t* qa = &q[(size_t)r * K]; const int8_t* wp = &Wp[(size_t)n * K]; const int8_t* wn = &W[(size_t)n * K]; const float* xa = &xr[(size_t)r * K];
      for (int k = 0; k < K; ++k) { acc += (int32_t)qa[k] * wp[k]; tr += (double)xa[k] * wn[k]; if (gs && k % 256 == 255) { const int gi = k / 256; fa = std::fma((float)acc, xs[(size_t)r * G + gi] - (gi + 1 < G ? xs[(size_t)r * G + gi + 1] : 0.0f), fa); } }
      const __bf16 expect = gs ? (__bf16)(fa * ws[n]) : (__bf16)((float)acc * xs[r] * ws[n]); bad += !(expect == c[(size_t)r * N + n]); tr *= ws[n]; const double e = (double)(float)c[(size_t)r * N + n] - tr; dd += e * e; rr += tr * tr; }
    printf("  gemm_i8 vs exact integer reference (%d rows): %ld mismatches of %ld;  end-to-end vs fp32 truth: rel %.3f%%\n", R, bad, (long)R * N, 100 * std::sqrt(dd / rr)); }
  return 0; }
