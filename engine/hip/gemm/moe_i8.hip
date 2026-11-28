// Validation + benchmark of the routed-expert W8A8 pipeline (moe_i8_k.hpp) for ONE MoE head with REAL expert weights.
// Activations are random bf16 and routing is synthetic (6 distinct experts per token); validation uses host emulation.
// usage: moe_i8 <ckpt_dir> [layer=20] [head=0] [tokens=57651] [check=1]
#include "moe_i8_k.hpp"
#include "mref/safetensors.hpp"
#include "mref/hadamard.hpp"
#include <algorithm>
#include <random>
#include <string>
#include <vector>
using namespace moe8;
static float ev_ms(hipEvent_t a, hipEvent_t b) { float ms; hipEventElapsedTime(&ms, a, b); return ms; }
static float swiglu_h(float g, float u) { g = std::min(g, 7.0f); u = std::min(std::max(u, -7.0f), 7.0f) + 1.0f; return g * u / (1.0f + std::exp(-1.702f * g)); }
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: moe_i8 <ckpt_dir> [layer] [head] [tokens] [check]\n"); return 2; }
  const int L = argc > 2 ? atoi(argv[2]) : 20, head = argc > 3 ? atoi(argv[3]) : 0, T = argc > 4 ? atoi(argv[4]) : 57651, check = argc > 5 ? atoi(argv[5]) : 1; const int E = 256, TOPK = 6;
  mref::Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); const std::string p = "block.layers." + std::to_string(L) + ".mlp.moe_mlp.";
  auto& tg = ck.get(p + "gate_proj.weight"); auto& tu = ck.get(p + "up_proj.weight"); auto& td = ck.get(p + "down_proj.weight");
  const int8_t* G = (const int8_t*)tg.data + (size_t)head * E * DE * DH; const int8_t* U = (const int8_t*)tu.data + (size_t)head * E * DE * DH; const int8_t* Dw = (const int8_t*)td.data + (size_t)head * E * DH * DE;
  const float* sg = (const float*)ck.get(p + "gate_proj.weight_scale").data + (size_t)head * E * DE; const float* su = (const float*)ck.get(p + "up_proj.weight_scale").data + (size_t)head * E * DE; const float* sd = (const float*)ck.get(p + "down_proj.weight_scale").data + (size_t)head * E * DH;
  // tiled weights
  std::vector<int8_t> Wgu((size_t)E * GU_BLOCKS * GU_KB * BNR * KB), Wd((size_t)E * DN_KB * BNR * KB);
  for (int e = 0; e < E; ++e) { for (int n = 0; n < DE; ++n) for (int k = 0; k < DH; ++k) { const int kk = 16 * (k % 16) + k / 16, rg = (n / 16) * 32 + n % 16, ru = rg + 16;
      Wgu[(((size_t)e * GU_BLOCKS + rg / BNR) * GU_KB + kk / KB) * (BNR * KB) + (size_t)(rg % BNR) * KB + kk % KB] = G[((size_t)e * DE + n) * DH + k];
      Wgu[(((size_t)e * GU_BLOCKS + ru / BNR) * GU_KB + kk / KB) * (BNR * KB) + (size_t)(ru % BNR) * KB + kk % KB] = U[((size_t)e * DE + n) * DH + k]; }
    for (int n = 0; n < DH; ++n) for (int k = 0; k < DE; ++k) { const int kin = k % 256, kk = (k / 256) * 256 + 16 * (kin % 16) + kin / 16; Wd[((size_t)e * DN_KB + kk / KB) * (BNR * KB) + (size_t)n * KB + kk % KB] = Dw[((size_t)e * DH + n) * DE + k]; } }
  // activations + synthetic routing
  std::mt19937 rg(11); std::normal_distribution<float> nd(0, 1); std::vector<__bf16> hx((size_t)T * DH); for (auto& v : hx) v = (__bf16)nd(rg);
  std::vector<int> sel((size_t)T * TOPK); std::vector<float> pr((size_t)T * TOPK); std::vector<int> cnt(E, 0); std::uniform_real_distribution<float> ur(0.5f, 1.5f);
  for (int t = 0; t < T; ++t) { float s = 0; for (int k = 0; k < TOPK; ++k) { int e; bool dup; do { e = (int)(rg() % E); if (rg() % 3 == 0) e = (int)(rg() % 64); dup = false; for (int j = 0; j < k; ++j) dup |= sel[(size_t)t * TOPK + j] == e; } while (dup); sel[(size_t)t * TOPK + k] = e; ++cnt[e]; pr[(size_t)t * TOPK + k] = ur(rg); s += pr[(size_t)t * TOPK + k]; }
    for (int k = 0; k < TOPK; ++k) pr[(size_t)t * TOPK + k] *= 4.9f / s; }
  std::vector<int> tile_exp, ebase(E), fill(E, 0); int tiles = 0; for (int e = 0; e < E; ++e) { ebase[e] = tiles * BMR; const int nt = (cnt[e] + BMR - 1) / BMR; for (int i = 0; i < nt; ++i) tile_exp.push_back(e); tiles += nt; }
  const long Rp = (long)tiles * BMR, R = (long)T * TOPK; std::vector<int> gather(Rp, -1), inv((size_t)T * TOPK); std::vector<float> prob(Rp, 0.0f);
  for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) { const int e = sel[(size_t)t * TOPK + k]; const int r = ebase[e] + fill[e]++; gather[r] = t; prob[r] = pr[(size_t)t * TOPK + k]; inv[(size_t)t * TOPK + k] = r; }
  printf("layer %d head %d: T=%d tokens, %ld routed rows in %d tiles of %d (%.1f%% padding), rows/expert min %d max %d\n", L, head, T, R, tiles, BMR, 100.0 * (Rp - R) / Rp, *std::min_element(cnt.begin(), cnt.end()), *std::max_element(cnt.begin(), cnt.end()));
  // device buffers
  __bf16 *dx, *dhid, *dy, *dout; int8_t *dxq, *dhq, *dwgu, *dwd; float *dsx, *dsh, *dsg, *dsu, *dsd, *dprob; int *dgather, *dtile, *dinv;
  CHECK(hipMalloc(&dx, hx.size() * 2)); CHECK(hipMalloc(&dxq, (size_t)T * DH)); CHECK(hipMalloc(&dsx, (size_t)T * 4)); CHECK(hipMalloc(&dhid, (size_t)Rp * DE * 2)); CHECK(hipMalloc(&dhq, (size_t)Rp * DE)); CHECK(hipMalloc(&dsh, (size_t)Rp * 4));
  CHECK(hipMalloc(&dy, (size_t)Rp * DH * 2)); CHECK(hipMalloc(&dout, (size_t)T * DH * 2)); CHECK(hipMalloc(&dwgu, Wgu.size())); CHECK(hipMalloc(&dwd, Wd.size())); CHECK(hipMalloc(&dsg, (size_t)E * DE * 4)); CHECK(hipMalloc(&dsu, (size_t)E * DE * 4)); CHECK(hipMalloc(&dsd, (size_t)E * DH * 4));
  CHECK(hipMalloc(&dprob, (size_t)Rp * 4)); CHECK(hipMalloc(&dgather, (size_t)Rp * 4)); CHECK(hipMalloc(&dtile, (size_t)tiles * 4)); CHECK(hipMalloc(&dinv, inv.size() * 4));
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dwgu, Wgu.data(), Wgu.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(dwd, Wd.data(), Wd.size(), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dsg, sg, (size_t)E * DE * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dsu, su, (size_t)E * DE * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dsd, sd, (size_t)E * DH * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dprob, prob.data(), (size_t)Rp * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dgather, gather.data(), (size_t)Rp * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dtile, tile_exp.data(), (size_t)tiles * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dinv, inv.data(), inv.size() * 4, hipMemcpyHostToDevice));
  GuArgs ga{dxq, dgather, dwgu, dsx, dsg, dsu, dtile, dhid, 0}; DnArgs da{dhq, dwd, dsh, dsd, dprob, dtile, dy, 0};
  hipEvent_t ev[6]; for (auto& e : ev) hipEventCreate(&e);
  auto run = [&](bool timed) {
    if (timed) hipEventRecord(ev[0]); g8::rotq8<1><<<T, 32>>>(dx, dxq, dsx, DH, DH, 0);
    if (timed) hipEventRecord(ev[1]); moe_gu<<<dim3(GU_BLOCKS, tiles), NTH>>>(ga);
    if (timed) hipEventRecord(ev[2]); g8::rotq8<8><<<(int)Rp, 32>>>(dhid, dhq, dsh, DE, DE, BMR);
    if (timed) hipEventRecord(ev[3]); moe_dn<<<tiles, NTH>>>(da);
    if (timed) hipEventRecord(ev[4]); moe_scatter<<<(T + 7) / 8, 256>>>(dy, dinv, dout, T, TOPK, DH);
    if (timed) { hipEventRecord(ev[5]); hipEventSynchronize(ev[5]); } };
  run(false); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize()); double tm[5] = {0}; const int reps = 5;
  for (int r = 0; r < reps; ++r) { run(true); for (int i = 0; i < 5; ++i) tm[i] += ev_ms(ev[i], ev[i + 1]) / reps; }
  const double tot = tm[0] + tm[1] + tm[2] + tm[3] + tm[4], ops = 2.0 * R * (3.0 * DH * DE);
  printf("  quantise x %.3f ms | gate/up+SwiGLU %.3f ms (%.0f TOPS) | rotate+quantise hid %.3f ms | down %.3f ms (%.0f TOPS) | scatter %.3f ms | TOTAL %.3f ms = %.1f TOPS-eq\n",
         tm[0], tm[1], 2.0 * R * 2 * DH * DE / tm[1] / 1e9, tm[2], tm[3], 2.0 * R * DH * DE / tm[3] / 1e9, tm[4], tot, ops / tot / 1e9);
  // chunked execution: the three expert stages run per chunk of tiles so hid / hq stay in cache instead of crossing DRAM twice
  for (int CT : {16, 32, 64, 128, 256, 512}) { if (CT > tiles) break; hipEvent_t c0, c1; hipEventCreate(&c0); hipEventCreate(&c1);
    auto runc = [&]() { g8::rotq8<1><<<T, 32>>>(dx, dxq, dsx, DH, DH, 0);
      for (int t0 = 0; t0 < tiles; t0 += CT) { const int nt = std::min(CT, tiles - t0); GuArgs g2 = ga; g2.tau0 = t0; DnArgs d2 = da; d2.tau0 = t0;
        moe_gu<<<dim3(GU_BLOCKS, nt), NTH>>>(g2); g8::rotq8<8><<<nt * BMR, 32>>>(dhid + (size_t)t0 * BMR * DE, dhq + (size_t)t0 * DN_KB * BMR * KB, dsh + (size_t)t0 * BMR, DE, DE, BMR); moe_dn<<<nt, NTH>>>(d2); }
      moe_scatter<<<(T + 7) / 8, 256>>>(dy, dinv, dout, T, TOPK, DH); };
    runc(); CHECK(hipDeviceSynchronize()); hipEventRecord(c0); for (int r = 0; r < reps; ++r) runc(); hipEventRecord(c1); hipEventSynchronize(c1); const float ms = ev_ms(c0, c1) / reps;
    printf("  chunked, %3d tiles per chunk (hid chunk %5.1f MB, %d launches): TOTAL %.3f ms = %.1f TOPS-eq\n", CT, CT * BMR * DE * 2 / 1e6, 3 * ((tiles + CT - 1) / CT) + 2, ms, ops / ms / 1e9); }
  if (check) {
    // (a) gate/up + SwiGLU vs host emulation from the GPU's own codes, 3 tiles
    std::vector<int8_t> xq((size_t)T * DH); std::vector<float> sx(T); CHECK(hipMemcpy(xq.data(), dxq, xq.size(), hipMemcpyDeviceToHost)); CHECK(hipMemcpy(sx.data(), dsx, (size_t)T * 4, hipMemcpyDeviceToHost));
    double dd = 0, rr = 0; long bad = 0, tot_dn = 0; double mxh = 0;
    for (int tau : {0, tiles / 2, tiles - 1}) { const int e = tile_exp[tau]; std::vector<__bf16> hid((size_t)BMR * DE), y((size_t)BMR * DH); std::vector<int8_t> hqt((size_t)DN_KB * BMR * KB); std::vector<float> sh(BMR);
      CHECK(hipMemcpy(hid.data(), dhid + (size_t)tau * BMR * DE, hid.size() * 2, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(y.data(), dy + (size_t)tau * BMR * DH, y.size() * 2, hipMemcpyDeviceToHost));
      CHECK(hipMemcpy(hqt.data(), dhq + (size_t)tau * DN_KB * BMR * KB, hqt.size(), hipMemcpyDeviceToHost)); CHECK(hipMemcpy(sh.data(), dsh + (size_t)tau * BMR, BMR * 4, hipMemcpyDeviceToHost));
      for (int i = 0; i < BMR; i += 5) { const long r = (long)tau * BMR + i; const int g = gather[r]; if (g < 0) { for (int n = 0; n < DE; ++n) bad += (float)hid[(size_t)i * DE + n] != 0.0f; continue; }
        for (int n = 0; n < DE; ++n) { int ag = 0, au = 0; for (int a = 0; a < 16; ++a) for (int b = 0; b < 16; ++b) { const int q = xq[(size_t)g * DH + 16 * b + a]; ag += q * G[((size_t)e * DE + n) * DH + 16 * a + b]; au += q * U[((size_t)e * DE + n) * DH + 16 * a + b]; }
          const float h = swiglu_h((float)ag * (sx[g] * sg[(size_t)e * DE + n]), (float)au * (sx[g] * su[(size_t)e * DE + n])); const double df = (double)(float)hid[(size_t)i * DE + n] - h; dd += df * df; rr += (double)h * h; mxh = std::max(mxh, std::fabs(df)); }
        // (b) down: exact given the GPU's hid codes
        for (int n = 0; n < DH; ++n) { int acc = 0; for (int kk = 0; kk < DE; ++kk) acc += (int)hqt[((size_t)(kk / KB) * BMR + i) * KB + kk % KB] * Wd[((size_t)e * DN_KB + kk / KB) * (BNR * KB) + (size_t)n * KB + kk % KB];
          const __bf16 ex = (__bf16)((float)acc * (sh[i] * prob[r]) * sd[(size_t)e * DH + n]); bad += !(ex == y[(size_t)i * DH + n]); ++tot_dn; } } }
    printf("  check: gate/up+SwiGLU vs host emulation rel %.2e (max abs %.2e); down vs exact integer reference: %ld mismatches of %ld\n", std::sqrt(dd / rr), mxh, bad, tot_dn);
    // (c) end to end vs fp32-activation reference (exact rotations, dequantised weights) for the first 48 tokens
    const int TC = std::min(T, 48); std::vector<__bf16> out((size_t)TC * DH); CHECK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost)); double d2 = 0, r2 = 0; std::vector<double> refo((size_t)TC * DH);
    for (int t = 0; t < TC; ++t) { float xr[DH]; for (int k = 0; k < DH; ++k) xr[k] = (float)hx[(size_t)t * DH + k]; mref::hadamard_group(xr, DH); std::vector<double> o(DH, 0.0);
      for (int k = 0; k < TOPK; ++k) { const int e = sel[(size_t)t * TOPK + k]; float hid[DE];
        for (int n = 0; n < DE; ++n) { double g = 0, u = 0; for (int q = 0; q < DH; ++q) { g += (double)xr[q] * G[((size_t)e * DE + n) * DH + q]; u += (double)xr[q] * U[((size_t)e * DE + n) * DH + q]; } hid[n] = swiglu_h((float)(g * sg[(size_t)e * DE + n]), (float)(u * su[(size_t)e * DE + n])); }
        for (int q = 0; q < DE; q += 256) mref::hadamard_group(hid + q, 256);
        for (int n = 0; n < DH; ++n) { double a = 0; for (int q = 0; q < DE; ++q) a += (double)hid[q] * Dw[((size_t)e * DH + n) * DE + q]; o[n] += a * sd[(size_t)e * DH + n] * pr[(size_t)t * TOPK + k]; } }
      for (int n = 0; n < DH; ++n) { refo[(size_t)t * DH + n] = o[n]; const double df = (double)(float)out[(size_t)t * DH + n] - o[n]; d2 += df * df; r2 += o[n] * o[n]; } }
    printf("  check: end to end (W8A8) vs fp32-activation reference, %d tokens: rel %.3f%%\n", TC, 100 * std::sqrt(d2 / r2));
    // ---------------- fused kernel (64-row tiles) ----------------
    { const int B6 = moe8f::BMR; std::vector<int> te6, eb6(E), fl6(E, 0); int nt6 = 0; for (int e = 0; e < E; ++e) { eb6[e] = nt6 * B6; const int k = (cnt[e] + B6 - 1) / B6; for (int i = 0; i < k; ++i) te6.push_back(e); nt6 += k; }
      const long Rp6 = (long)nt6 * B6; std::vector<int> ga6(Rp6, -1), inv6((size_t)T * TOPK); std::vector<float> pb6(Rp6, 0.0f);
      for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) { const int e = sel[(size_t)t * TOPK + k]; const int r = eb6[e] + fl6[e]++; ga6[r] = t; pb6[r] = pr[(size_t)t * TOPK + k]; inv6[(size_t)t * TOPK + k] = r; }
      int *dg6, *dt6, *di6; float* dp6; __bf16 *dy6, *dout6; CHECK(hipMalloc(&dg6, (size_t)Rp6 * 4)); CHECK(hipMalloc(&dt6, (size_t)nt6 * 4)); CHECK(hipMalloc(&di6, inv6.size() * 4)); CHECK(hipMalloc(&dp6, (size_t)Rp6 * 4)); CHECK(hipMalloc(&dy6, (size_t)Rp6 * DH * 2)); CHECK(hipMalloc(&dout6, (size_t)T * DH * 2));
      CHECK(hipMemcpy(dg6, ga6.data(), (size_t)Rp6 * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dt6, te6.data(), (size_t)nt6 * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(di6, inv6.data(), inv6.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dp6, pb6.data(), (size_t)Rp6 * 4, hipMemcpyHostToDevice));
      moe8f::FArgs fa{dxq, dg6, dwgu, dwd, dsx, dsg, dsu, dsd, dp6, dt6, dy6, 0};
      auto runf = [&]() { g8::rotq8<1><<<T, 32>>>(dx, dxq, dsx, DH, DH, 0); moe8f::moe_fused<<<nt6, moe8f::NTH>>>(fa); moe8::moe_scatter<<<(T + 7) / 8, 256>>>(dy6, di6, dout6, T, TOPK, DH); };
      runf(); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize()); hipEvent_t f0, f1; hipEventCreate(&f0); hipEventCreate(&f1); hipEventRecord(f0); for (int r = 0; r < reps; ++r) runf(); hipEventRecord(f1); hipEventSynchronize(f1); const float fms = ev_ms(f0, f1) / reps;
      printf("FUSED kernel: %d tiles of %d rows (%.1f%% padding): TOTAL %.3f ms = %.1f TOPS-eq (v1 %.3f ms)\n", nt6, B6, 100.0 * (Rp6 - R) / Rp6, fms, ops / fms / 1e9, tot);
      std::vector<__bf16> of((size_t)TC * DH); CHECK(hipMemcpy(of.data(), dout6, of.size() * 2, hipMemcpyDeviceToHost)); double a2 = 0, b2 = 0, c2 = 0, e2 = 0;
      for (size_t i = 0; i < of.size(); ++i) { const double f = (float)of[i], v = (float)out[i], rf = refo[i]; a2 += (f - rf) * (f - rf); b2 += rf * rf; c2 += (f - v) * (f - v); e2 += v * v; }
      printf("  check: fused vs fp32-activation reference: rel %.3f%%;  fused vs v1 pipeline: rel %.3f%%\n", 100 * std::sqrt(a2 / b2), 100 * std::sqrt(c2 / e2)); } }
  return 0; }
