// benchmark + self-check for the kernels in attn_q8_k.hpp (random inputs)
#include "attn_q8_k.hpp"
using namespace aq8;
int main(int argc, char** argv) {
  const int S = argc > 1 ? atoi(argv[1]) : 4096, H = argc > 2 ? atoi(argv[2]) : 6, B = argc > 3 ? atoi(argv[3]) : 1, checkrows = argc > 4 ? atoi(argv[4]) : 512;
  const float qk_std = argc > 5 ? atof(argv[5]) : 1.0f;  // larger -> peakier attention
  const long n = (long)B * S * H * D; std::vector<__bf16> hq(n), hk(n), hv(n); std::vector<float> hs(H); std::mt19937 g(7); std::normal_distribution<float> nd(0, 1);
  for (long i = 0; i < n; ++i) { hq[i] = (__bf16)(nd(g) * qk_std); hk[i] = (__bf16)(nd(g) * qk_std); hv[i] = (__bf16)nd(g); } for (auto& x : hs) x = nd(g);
  const int Spad = (S + 63) / 64 * 64; const long ts = (long)H * D, bs = (long)S * H * D;
  __bf16 *dq, *dk, *dv, *dout; float *ds, *dsq, *dsk, *dl; int8_t *dq8, *dk8; uint8_t* dvt; unsigned* dvm;
  CHECK(hipMalloc(&dq, n * 2)); CHECK(hipMalloc(&dk, n * 2)); CHECK(hipMalloc(&dv, n * 2)); CHECK(hipMalloc(&dout, n * 2)); CHECK(hipMalloc(&ds, H * 4)); CHECK(hipMalloc(&dl, (long)B * H * S * 4));
  CHECK(hipMalloc(&dq8, n)); CHECK(hipMalloc(&dk8, n)); CHECK(hipMalloc(&dsq, (long)B * H * S * 4)); CHECK(hipMalloc(&dsk, (long)B * H * S * 4)); CHECK(hipMalloc(&dvt, (long)B * H * D * Spad)); CHECK(hipMalloc(&dvm, (long)B * H * D * 4));
  CHECK(hipMemcpy(dq, hq.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dk, hk.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dv, hv.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(ds, hs.data(), H * 4, hipMemcpyHostToDevice));
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1); float ms;
  auto prep = [&]() { quant_rows_i8<<<dim3((S + 7) / 8, H, B), 256>>>(dq, dq8, dsq, S, H, ts, bs, 0); quant_rows_i8<<<dim3((S + 7) / 8, H, B), 256>>>(dk, dk8, dsk, S, H, ts, bs, 0);
    CHECK(hipMemset(dvm, 0, (long)B * H * D * 4)); vmax_kernel<<<dim3(64, H, B), D>>>(dv, dvm, S, H, ts, bs); quant_vt_fp8<<<dim3(Spad / 64, H, B), 256>>>(dv, dvm, dvt, S, Spad, H, ts, bs); };
  prep(); CHECK(hipDeviceSynchronize());
  hipEventRecord(e0); prep(); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); printf("prep (Q,K int8 rows; V fp8 transposed): %.3f ms\n", ms);
  Args a{dq8, dk8, dsq, dsk, dvt, dvm, ds, dout, dl, S, Spad, H, bs, ts, 1.0f / sqrtf((float)D)};
  dim3 grid((S + BM - 1) / BM, H, B); attn_fwd_q8<<<grid, NT>>>(a); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
  const int reps = S > 20000 ? 3 : 20; hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_q8<<<grid, NT>>>(a); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
  printf("attn_fwd_q8 v3: B=%d H=%d S=%d: %.3f ms  %.1f TOPS-eq\n", B, H, S, ms, 4.0 * B * H * (double)S * S * D / ms / 1e9);
  auto check = [&](const char* name) { if (checkrows <= 0) return; const int rows = std::min(checkrows, S); static float* dref = nullptr; static bool done = false; std::vector<float> ref((long)B * rows * H * D);
    if (!done) { CHECK(hipMalloc(&dref, (long)B * rows * H * D * 4)); attn_ref<<<dim3((rows + 63) / 64, H, B), 64>>>(dq, dk, dv, ds, dref, S, H, 1.0f / sqrtf((float)D), rows); CHECK(hipDeviceSynchronize()); done = true; }
    std::vector<__bf16> out(n); CHECK(hipMemcpy(ref.data(), dref, ref.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost));
    double dd = 0, rr = 0; for (int b = 0; b < B; ++b) for (int t = 0; t < rows; ++t) for (int hh = 0; hh < H * D; ++hh) { double r = ref[((long)b * rows + t) * H * D + hh], o = (float)out[(long)b * S * H * D + (long)t * H * D + hh]; dd += (o - r) * (o - r); rr += r * r; }
    printf("  %s vs fp32 reference (%d rows): rel %.3e\n", name, rows, std::sqrt(dd / rr)); };
  check("v3 (fp8 PV)");
  // v3b
  quant_vt_i8<<<dim3(Spad / 64, H, B), 256>>>(dv, dvm, (int8_t*)dvt, S, Spad, H, ts, bs); CHECK(hipDeviceSynchronize());
  attn_fwd_q8b<<<grid, NT>>>(a); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
  hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_q8b<<<grid, NT>>>(a); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
  printf("attn_fwd_q8b v3b (u8 P x int8 V): %.3f ms  %.1f TOPS-eq\n", ms, 4.0 * B * H * (double)S * S * D / ms / 1e9);
  check("v3b (int8 PV)");
  // v4: K per 16-key group, rows padded to Spad (zero keys masked in-kernel)
  int8_t* dk8p; float* dksc; CHECK(hipMalloc(&dk8p, (long)B * H * Spad * D)); CHECK(hipMalloc(&dksc, (long)B * H * (Spad / 16) * 4)); CHECK(hipMemset(dk8p, 0, (long)B * H * Spad * D));
  quant_k_g16<<<dim3(Spad / 16, H, B), 512>>>(dk, dk8p, dksc, S, Spad, H, ts, bs, 0); CHECK(hipDeviceSynchronize());
  Args4 a4{dq8, dk8p, dsq, dksc, (const int8_t*)dvt, dvm, ds, dout, dl, S, Spad, H, bs, ts, 1.0f / sqrtf((float)D)};
  attn_fwd_q8v4<<<grid, NT>>>(a4); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
  hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_q8v4<<<grid, NT>>>(a4); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
  printf("attn_fwd_q8v4 v4 (lean softmax, tile-max u8 P): %.3f ms  %.1f TOPS-eq\n", ms, 4.0 * B * H * (double)S * S * D / ms / 1e9);
  check("v4");
  attn_fwd_q8v5<<<grid, NT>>>(a4); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
  hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_q8v5<<<grid, NT>>>(a4); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
  printf("attn_fwd_q8v5 v5 (+float-bias conversion): %.3f ms  %.1f TOPS-eq\n", ms, 4.0 * B * H * (double)S * S * D / ms / 1e9);
  check("v5");
  { int8_t* dvtt0; unsigned* dstat0; CHECK(hipMalloc(&dvtt0, (long)B * H * D * Spad)); CHECK(hipMalloc(&dstat0, 32)); quant_vt_i8_tiled<<<dim3(Spad / 64, H, B), 256>>>(dv, dvm, dvtt0, S, Spad, H, ts, bs); CHECK(hipDeviceSynchronize());
    Args6 a6{dq8, dk8p, dsq, dksc, dvtt0, dvm, ds, dout, dl, S, Spad, H, bs, ts, 1.0f / sqrtf((float)D), 1e30f, dstat0};
    auto tm6 = [&](const char* nm, auto launch) { launch(); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize()); hipEventRecord(e0); for (int r = 0; r < reps; ++r) launch(); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps; printf("v6 variant %-58s %.3f ms  %.1f TOPS-eq\n", nm, ms, 4.0 * B * H * (double)S * S * D / ms / 1e9); };
    tm6("tiled V only (syncthreads, no group skip)", [&] { attn_fwd_q8v6<0, 0, 0><<<grid, NT>>>(a6); });
    tm6("tiled V + LDS-only barriers", [&] { attn_fwd_q8v6<0, 0, 1><<<grid, NT>>>(a6); });
    tm6("tiled V + group skip branches", [&] { attn_fwd_q8v6<0, 1, 0><<<grid, NT>>>(a6); });
    tm6("tiled V + LDS-only barriers + group skip branches", [&] { attn_fwd_q8v6<0, 1, 1><<<grid, NT>>>(a6); }); }
  { const int Sp7 = (S + 127) / 128 * 128; int8_t *dk7, *dvt7; float* dks7; CHECK(hipMalloc(&dk7, (long)B * H * Sp7 * D)); CHECK(hipMalloc(&dvt7, (long)B * H * D * Sp7)); CHECK(hipMalloc(&dks7, (long)B * H * (Sp7 / 16) * 4));
    quant_k_g16<<<dim3(Sp7 / 16, H, B), 512>>>(dk, dk7, dks7, S, Sp7, H, ts, bs, 0); CHECK(hipMemset(dvt7, 0, (long)B * H * D * Sp7)); quant_vt_i8_tiled<<<dim3((S + 63) / 64, H, B), 256>>>(dv, dvm, dvt7, S, Sp7, H, ts, bs, 128); CHECK(hipDeviceSynchronize());
    Args6 a7{dq8, dk7, dsq, dks7, dvt7, dvm, ds, dout, dl, S, Sp7, H, bs, ts, 1.0f / sqrtf((float)D), 1e30f, nullptr};
    attn_fwd_q8v7<<<grid, NT>>>(a7); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
    hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_q8v7<<<grid, NT>>>(a7); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
    printf("attn_fwd_q8v7 v7 (128-key tiles, bias trick on scores): %.3f ms  %.1f TOPS-eq\n", ms, 4.0 * B * H * (double)S * S * D / ms / 1e9); check("v7"); }
  { int8_t* dvtt; unsigned* dstat; CHECK(hipMalloc(&dvtt, (long)B * H * D * Spad)); CHECK(hipMalloc(&dstat, 8 * 4)); quant_vt_i8_tiled<<<dim3(Spad / 64, H, B), 256>>>(dv, dvm, dvtt, S, Spad, H, ts, bs); CHECK(hipDeviceSynchronize());
    for (float skip : {1e30f, 20.0f, 12.0f}) { Args6 a6{dq8, dk8p, dsq, dksc, dvtt, dvm, ds, dout, dl, S, Spad, H, bs, ts, 1.0f / sqrtf((float)D), skip, dstat};
      attn_fwd_q8v6<0><<<grid, NT>>>(a6); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
      hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_q8v6<0><<<grid, NT>>>(a6); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
      CHECK(hipMemset(dstat, 0, 32)); attn_fwd_q8v6<1><<<grid, NT>>>(a6); CHECK(hipDeviceSynchronize()); unsigned st8[8]; CHECK(hipMemcpy(st8, dstat, 32, hipMemcpyDeviceToHost)); attn_fwd_q8v6<0><<<grid, NT>>>(a6); CHECK(hipDeviceSynchronize());
      char nm[96]; snprintf(nm, sizeof nm, "v6 skip %s", skip > 1e20f ? "off" : (skip == 20.0f ? "20" : "12"));
      printf("attn_fwd_q8v6 (%s): %.3f ms  %.1f TOPS-eq | tiles skipped %.1f%%, zero 16-key groups in processed tiles %.1f%%\n", nm, ms, 4.0 * B * H * (double)S * S * D / ms / 1e9, 100.0 * st8[1] / std::max(st8[0], 1u), 100.0 * st8[2] / std::max(4 * st8[3], 1u)); check(nm); } }
  if (0) { const int rows = std::min(checkrows, S); float* dref; CHECK(hipMalloc(&dref, (long)B * rows * H * D * 4));
    attn_ref<<<dim3((rows + 63) / 64, H, B), 64>>>(dq, dk, dv, ds, dref, S, H, 1.0f / sqrtf((float)D), rows); CHECK(hipDeviceSynchronize());
    std::vector<float> ref((long)B * rows * H * D); std::vector<__bf16> out(n); CHECK(hipMemcpy(ref.data(), dref, ref.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost));
    double dd = 0, rr = 0; for (int b = 0; b < B; ++b) for (int t = 0; t < rows; ++t) for (int hh = 0; hh < H * D; ++hh) { double r = ref[((long)b * rows + t) * H * D + hh], o = (float)out[(long)b * S * H * D + (long)t * H * D + hh]; dd += (o - r) * (o - r); rr += r * r; }
    printf("vs fp32 reference (%d rows): rel %.3e\n", rows, std::sqrt(dd / rr)); }
  return 0; }
