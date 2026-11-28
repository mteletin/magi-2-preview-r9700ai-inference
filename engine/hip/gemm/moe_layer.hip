// One MoE head entirely on the GPU: router -> top-6 -> grouping -> quantise x -> fused experts -> scatter. Real router and expert
// weights, random bf16 activations. Checks: routing vs a host fp32 reference, table consistency, fused output with GPU-built tables
// vs host-built tables (must be identical), end to end vs the fp32-activation reference.
// usage: moe_layer <ckpt_dir> [layer=20] [head=0] [tokens=57651]
#include "moe_i8_k.hpp"
#include "route_k.hpp"
#include "mref/safetensors.hpp"
#include "mref/hadamard.hpp"
#include <algorithm>
#include <random>
#include <set>
#include <string>
#include <vector>
static float ev_ms(hipEvent_t a, hipEvent_t b) { float ms; hipEventElapsedTime(&ms, a, b); return ms; }
static float swiglu_h(float g, float u) { g = std::min(g, 7.0f); u = std::min(std::max(u, -7.0f), 7.0f) + 1.0f; return g * u / (1.0f + std::exp(-1.702f * g)); }
int main(int argc, char** argv) {
  if (argc < 2) return 2; const int L = argc > 2 ? atoi(argv[2]) : 20, head = argc > 3 ? atoi(argv[3]) : 0, T = argc > 4 ? atoi(argv[4]) : 57651; const int E = 256, TOPK = 6, DH = 256, DE = 1280, B6 = moe8f::BMR;
  mref::Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); const std::string p = "block.layers." + std::to_string(L) + ".mlp.moe_mlp.";
  const int8_t* G = (const int8_t*)ck.get(p + "gate_proj.weight").data + (size_t)head * E * DE * DH; const int8_t* U = (const int8_t*)ck.get(p + "up_proj.weight").data + (size_t)head * E * DE * DH; const int8_t* Dw = (const int8_t*)ck.get(p + "down_proj.weight").data + (size_t)head * E * DH * DE;
  const float* sg = (const float*)ck.get(p + "gate_proj.weight_scale").data + (size_t)head * E * DE; const float* su = (const float*)ck.get(p + "up_proj.weight_scale").data + (size_t)head * E * DE; const float* sd = (const float*)ck.get(p + "down_proj.weight_scale").data + (size_t)head * E * DH;
  const float* Wr = (const float*)ck.get(p + "router.weight").data + (size_t)head * E * DH; const float* br = (const float*)ck.get(p + "router.bias").data + (size_t)head * E;
  // expert weights, tiled as in moe_i8.hip
  using moe8::GU_BLOCKS; using moe8::GU_KB; using moe8::DN_KB; const int BNR = moe8::BNR, KB = moe8::KB;
  std::vector<int8_t> Wgu((size_t)E * GU_BLOCKS * GU_KB * BNR * KB), Wd((size_t)E * DN_KB * BNR * KB);
  for (int e = 0; e < E; ++e) { for (int n = 0; n < DE; ++n) for (int k = 0; k < DH; ++k) { const int kk = 16 * (k % 16) + k / 16, rg = (n / 16) * 32 + n % 16, ru = rg + 16;
      Wgu[(((size_t)e * GU_BLOCKS + rg / BNR) * GU_KB + kk / KB) * (BNR * KB) + (size_t)(rg % BNR) * KB + kk % KB] = G[((size_t)e * DE + n) * DH + k];
      Wgu[(((size_t)e * GU_BLOCKS + ru / BNR) * GU_KB + kk / KB) * (BNR * KB) + (size_t)(ru % BNR) * KB + kk % KB] = U[((size_t)e * DE + n) * DH + k]; }
    for (int n = 0; n < DH; ++n) for (int k = 0; k < DE; ++k) { const int kin = k % 256, kk = (k / 256) * 256 + 16 * (kin % 16) + kin / 16; Wd[((size_t)e * DN_KB + kk / KB) * (BNR * KB) + (size_t)n * KB + kk % KB] = Dw[((size_t)e * DH + n) * DE + k]; } }
  // router weights: fp32 = hi + mid + lo (bf16 each), tiled [part][K-block][n][64]
  std::vector<__bf16> Wrt((size_t)rt::NPART * (DH / rt::KE) * E * rt::KE);
  for (int n = 0; n < E; ++n) for (int k = 0; k < DH; ++k) { const float w = Wr[(size_t)n * DH + k]; const __bf16 hi = (__bf16)w, mid = (__bf16)(w - (float)hi), lo = (__bf16)(w - (float)hi - (float)mid); const __bf16 part[3] = {hi, mid, lo};
    for (int q = 0; q < 3; ++q) Wrt[(((size_t)q * (DH / rt::KE) + k / rt::KE) * E + n) * rt::KE + k % rt::KE] = part[q]; }
  std::mt19937 rg(11); std::normal_distribution<float> nd(0, 1); std::vector<__bf16> hx((size_t)T * DH); for (auto& v : hx) v = (__bf16)nd(rg);
  const int nt_max = (int)(((long)T * TOPK + B6 - 1) / B6) + E; const long Rp = (long)nt_max * B6;
  __bf16 *dx, *dwr, *dy, *dout, *dy2, *dout2; float *dscore, *dbias, *dprob, *dprob_p, *dsx, *dsg, *dsu, *dsd, *dprob_p2; int *dsel, *debase, *dtile, *dnt, *dgather, *dinv, *dgather2, *dinv2, *dtile2; unsigned *dcnt, *dfill; int8_t *dxq, *dwgu, *dwd;
  CHECK(hipMalloc(&dx, hx.size() * 2)); CHECK(hipMalloc(&dwr, Wrt.size() * 2)); CHECK(hipMalloc(&dscore, (size_t)T * E * 4)); CHECK(hipMalloc(&dbias, E * 4)); CHECK(hipMalloc(&dsel, (size_t)T * TOPK * 4)); CHECK(hipMalloc(&dprob, (size_t)T * TOPK * 4));
  CHECK(hipMalloc(&dcnt, E * 4)); CHECK(hipMalloc(&dfill, E * 4)); CHECK(hipMalloc(&debase, E * 4)); CHECK(hipMalloc(&dtile, (size_t)nt_max * 4)); CHECK(hipMalloc(&dnt, 4)); CHECK(hipMalloc(&dgather, (size_t)Rp * 4)); CHECK(hipMalloc(&dprob_p, (size_t)Rp * 4)); CHECK(hipMalloc(&dinv, (size_t)T * TOPK * 4));
  CHECK(hipMalloc(&dxq, (size_t)T * DH)); CHECK(hipMalloc(&dsx, (size_t)T * 4)); CHECK(hipMalloc(&dwgu, Wgu.size())); CHECK(hipMalloc(&dwd, Wd.size())); CHECK(hipMalloc(&dsg, (size_t)E * DE * 4)); CHECK(hipMalloc(&dsu, (size_t)E * DE * 4)); CHECK(hipMalloc(&dsd, (size_t)E * DH * 4));
  CHECK(hipMalloc(&dy, (size_t)Rp * DH * 2)); CHECK(hipMalloc(&dout, (size_t)T * DH * 2));
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dwr, Wrt.data(), Wrt.size() * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dbias, br, E * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dwgu, Wgu.data(), Wgu.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(dwd, Wd.data(), Wd.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(dsg, sg, (size_t)E * DE * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dsu, su, (size_t)E * DE * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dsd, sd, (size_t)E * DH * 4, hipMemcpyHostToDevice));
  moe8f::FArgs fa{dxq, dgather, dwgu, dwd, dsx, dsg, dsu, dsd, dprob_p, dtile, dy, 0};
  hipEvent_t ev[8]; for (auto& e : ev) hipEventCreate(&e);
  auto run = [&](bool timed) {
    if (timed) hipEventRecord(ev[0]);
    rt::router_scores<<<(T + rt::BMR - 1) / rt::BMR, rt::NTH>>>(dx, DH, dwr, dscore, T);
    if (timed) hipEventRecord(ev[1]);
    CHECK(hipMemsetAsync(dcnt, 0, E * 4, 0)); rt::topk<TOPK><<<(T + 7) / 8, 256>>>(dscore, dbias, dsel, dprob, dcnt, T, 4.9f);
    if (timed) hipEventRecord(ev[2]);
    CHECK(hipMemsetAsync(dtile, 0xFF, (size_t)nt_max * 4, 0)); CHECK(hipMemsetAsync(dgather, 0xFF, (size_t)Rp * 4, 0)); CHECK(hipMemsetAsync(dprob_p, 0, (size_t)Rp * 4, 0));
    rt::route_prefix<<<1, E>>>(dcnt, debase, dfill, dtile, dnt, B6); rt::route_place<TOPK><<<(int)(((long)T * TOPK + 255) / 256), 256>>>(dsel, dprob, debase, dfill, dgather, dprob_p, dinv, T);
    if (timed) hipEventRecord(ev[3]);
    g8::rotq8<1><<<T, 32>>>(dx, dxq, dsx, DH, DH, 0);
    if (timed) hipEventRecord(ev[4]);
    moe8f::moe_fused<<<nt_max, moe8f::NTH>>>(fa);
    if (timed) hipEventRecord(ev[5]);
    moe8::moe_scatter<<<(T + 7) / 8, 256>>>(dy, dinv, dout, T, TOPK, DH);
    if (timed) { hipEventRecord(ev[6]); hipEventSynchronize(ev[6]); } };
  run(false); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize()); double tm[6] = {0}; const int reps = 5; for (int r = 0; r < reps; ++r) { run(true); for (int i = 0; i < 6; ++i) tm[i] += ev_ms(ev[i], ev[i + 1]) / reps; }
  const double tot = tm[0] + tm[1] + tm[2] + tm[3] + tm[4] + tm[5];
  printf("layer %d head %d, T=%d: router %.3f ms | top-%d %.3f ms | group %.3f ms | quantise x %.3f ms | fused experts %.3f ms | scatter %.3f ms | TOTAL %.3f ms per head\n", L, head, T, tm[0], TOPK, tm[1], tm[2], tm[3], tm[4], tm[5], tot);
  // ---- checks ----
  std::vector<int> sel((size_t)T * TOPK), inv((size_t)T * TOPK), tile(nt_max), gather(Rp); std::vector<float> prob((size_t)T * TOPK), prob_p(Rp); std::vector<unsigned> cnt(E); int ntiles = 0;
  CHECK(hipMemcpy(sel.data(), dsel, sel.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(prob.data(), dprob, prob.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(inv.data(), dinv, inv.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(tile.data(), dtile, tile.size() * 4, hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(gather.data(), dgather, gather.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(prob_p.data(), dprob_p, prob_p.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(cnt.data(), dcnt, E * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(&ntiles, dnt, 4, hipMemcpyDeviceToHost));
  // (1) routing vs host fp32 reference on the first rows
  const int TR = std::min(T, 4096); long rows_diff = 0, sel_diff = 0; double pmax = 0, min_margin_bad = 1e9;
  for (int t = 0; t < TR; ++t) { float score[256], key[256]; for (int n = 0; n < E; ++n) { double a = 0; for (int k = 0; k < DH; ++k) a += (double)(float)hx[(size_t)t * DH + k] * Wr[(size_t)n * DH + k]; score[n] = 1.0f / (1.0f + std::exp(-(float)a)); key[n] = score[n] + br[n]; }
    int hs[6]; bool used[256] = {false}; float ssum = 0; for (int k = 0; k < TOPK; ++k) { int b = -1; for (int n = 0; n < E; ++n) if (!used[n] && (b < 0 || key[n] > key[b])) b = n; hs[k] = b; used[b] = true; ssum += score[b]; }
    float k7 = -1e30f; for (int n = 0; n < E; ++n) if (!used[n]) k7 = std::max(k7, key[n]);
    std::set<int> a(hs, hs + TOPK), g(sel.begin() + (size_t)t * TOPK, sel.begin() + (size_t)t * TOPK + TOPK); int d = 0; for (int e : a) d += !g.count(e); sel_diff += d; if (d) { ++rows_diff; min_margin_bad = std::min(min_margin_bad, (double)(key[hs[TOPK - 1]] - k7)); }
    else for (int k = 0; k < TOPK; ++k) { const int e = sel[(size_t)t * TOPK + k]; pmax = std::max(pmax, (double)std::fabs(prob[(size_t)t * TOPK + k] - score[e] / std::max(ssum, 1e-12f) * 4.9f)); } }
  printf("  routing vs host fp32 reference (%d rows): %ld rows differ (%ld of %d selections)%s; max |prob diff| on matching rows %.2e\n", TR, rows_diff, sel_diff, TR * TOPK, rows_diff ? "" : " -> identical", pmax);
  if (rows_diff) printf("    smallest 6th/7th key margin among differing rows: %.2e\n", min_margin_bad);
  // (2) table consistency
  long csum = 0, bad = 0; for (unsigned c : cnt) csum += c; int nt_ref = 0; for (unsigned c : cnt) nt_ref += (c + B6 - 1) / B6;
  for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) { const int s = inv[(size_t)t * TOPK + k]; if (s < 0 || s >= (long)ntiles * B6 || gather[s] != t || tile[s / B6] != sel[(size_t)t * TOPK + k] || prob_p[s] != prob[(size_t)t * TOPK + k]) ++bad; }
  long valid = 0; for (long r = 0; r < Rp; ++r) valid += gather[r] >= 0;
  printf("  tables: %ld routed rows counted (expect %ld), %d tiles (expect %d, grid upper bound %d), %ld valid slots, %ld inconsistent entries\n", csum, (long)T * TOPK, ntiles, nt_ref, nt_max, valid, bad);
  // (3) same sel/prob, tables built on the host in deterministic order -> output must be identical
  { std::vector<int> eb(E), fl(E, 0), te, ga(Rp, -1), iv((size_t)T * TOPK); std::vector<float> pb(Rp, 0.0f); int nt = 0; for (int e = 0; e < E; ++e) { eb[e] = nt * B6; const int k = (cnt[e] + B6 - 1) / B6; for (int i = 0; i < k; ++i) te.push_back(e); nt += k; } te.resize(nt_max, -1);
    for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) { const int e = sel[(size_t)t * TOPK + k]; const int r = eb[e] + fl[e]++; ga[r] = t; pb[r] = prob[(size_t)t * TOPK + k]; iv[(size_t)t * TOPK + k] = r; }
    CHECK(hipMalloc(&dgather2, (size_t)Rp * 4)); CHECK(hipMalloc(&dprob_p2, (size_t)Rp * 4)); CHECK(hipMalloc(&dinv2, iv.size() * 4)); CHECK(hipMalloc(&dtile2, (size_t)nt_max * 4)); CHECK(hipMalloc(&dy2, (size_t)Rp * DH * 2)); CHECK(hipMalloc(&dout2, (size_t)T * DH * 2));
    CHECK(hipMemcpy(dgather2, ga.data(), (size_t)Rp * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dprob_p2, pb.data(), (size_t)Rp * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dinv2, iv.data(), iv.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dtile2, te.data(), (size_t)nt_max * 4, hipMemcpyHostToDevice));
    moe8f::FArgs f2{dxq, dgather2, dwgu, dwd, dsx, dsg, dsu, dsd, dprob_p2, dtile2, dy2, 0}; moe8f::moe_fused<<<nt_max, moe8f::NTH>>>(f2); moe8::moe_scatter<<<(T + 7) / 8, 256>>>(dy2, dinv2, dout2, T, TOPK, DH); CHECK(hipDeviceSynchronize());
    std::vector<__bf16> o1((size_t)T * DH), o2((size_t)T * DH); CHECK(hipMemcpy(o1.data(), dout, o1.size() * 2, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(o2.data(), dout2, o2.size() * 2, hipMemcpyDeviceToHost)); long mm = 0; for (size_t i = 0; i < o1.size(); ++i) mm += !(o1[i] == o2[i]);
    printf("  output with GPU-built tables vs host-built tables: %ld mismatches of %zu values\n", mm, o1.size());
    // (4) end to end vs fp32-activation reference (GPU routing decisions, exact rotations, dequantised weights), first 48 tokens
    const int TC = std::min(T, 48); double d2 = 0, r2 = 0;
    for (int t = 0; t < TC; ++t) { float xr[256]; for (int k = 0; k < DH; ++k) xr[k] = (float)hx[(size_t)t * DH + k]; mref::hadamard_group(xr, DH); std::vector<double> o(DH, 0.0);
      for (int k = 0; k < TOPK; ++k) { const int e = sel[(size_t)t * TOPK + k]; float hid[1280];
        for (int n = 0; n < DE; ++n) { double g = 0, u = 0; for (int q = 0; q < DH; ++q) { g += (double)xr[q] * G[((size_t)e * DE + n) * DH + q]; u += (double)xr[q] * U[((size_t)e * DE + n) * DH + q]; } hid[n] = swiglu_h((float)(g * sg[(size_t)e * DE + n]), (float)(u * su[(size_t)e * DE + n])); }
        for (int q = 0; q < DE; q += 256) mref::hadamard_group(hid + q, 256);
        for (int n = 0; n < DH; ++n) { double a = 0; for (int q = 0; q < DE; ++q) a += (double)hid[q] * Dw[((size_t)e * DH + n) * DE + q]; o[n] += a * sd[(size_t)e * DH + n] * prob[(size_t)t * TOPK + k]; } }
      for (int n = 0; n < DH; ++n) { const double df = (double)(float)o1[(size_t)t * DH + n] - o[n]; d2 += df * df; r2 += o[n] * o[n]; } }
    printf("  end to end vs fp32-activation reference (%d tokens): rel %.3f%%\n", TC, 100 * std::sqrt(d2 / r2)); }
  unsigned cmin = *std::min_element(cnt.begin(), cnt.end()), cmax = *std::max_element(cnt.begin(), cnt.end()); printf("  routed rows per expert with the real router on random inputs: min %u, max %u (mean %.0f)\n", cmin, cmax, (double)T * TOPK / E);
  return 0; }
