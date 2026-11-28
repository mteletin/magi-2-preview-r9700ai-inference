// benchmark + self-check for the kernels in attn_bf16_k.hpp (random inputs)
#include "attn_bf16_k.hpp"
using namespace abf;
int main(int argc, char** argv) {
  const int S = argc > 1 ? atoi(argv[1]) : 2048, H = argc > 2 ? atoi(argv[2]) : 6, B = argc > 3 ? atoi(argv[3]) : 1, check = argc > 4 ? atoi(argv[4]) : 1;
  // 1) layout probe
  { std::vector<__bf16> A(256), Bm(256); std::vector<float> Dh(256), R(256, 0.f); std::mt19937 g(1); std::uniform_int_distribution<int> u(-4, 4);
    for (int i = 0; i < 256; ++i) { A[i] = (__bf16)(float)u(g); Bm[i] = (__bf16)(float)u(g); }
    for (int mm = 0; mm < 16; ++mm) for (int n = 0; n < 16; ++n) for (int k = 0; k < 16; ++k) R[mm * 16 + n] += (float)A[mm * 16 + k] * (float)Bm[k * 16 + n];
    __bf16 *dA, *dB; float* dD; CHECK(hipMalloc(&dA, 512)); CHECK(hipMalloc(&dB, 512)); CHECK(hipMalloc(&dD, 1024));
    CHECK(hipMemcpy(dA, A.data(), 512, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dB, Bm.data(), 512, hipMemcpyHostToDevice));
    wmma_probe<<<1, 32>>>(dA, dB, dD); CHECK(hipMemcpy(Dh.data(), dD, 1024, hipMemcpyDeviceToHost)); int bad = 0; for (int i = 0; i < 256; ++i) bad += Dh[i] != R[i];
    printf("wmma layout probe: %s (%d/256 mismatches)\n", bad ? "FAILED" : "ok", bad); if (bad) return 1; }
  // 2) attention: layout [b][t][h][d], random inputs; q,k ~ N(0,1) like post-RMSNorm values, v ~ N(0,1), sinks ~ N(0,1)
  const long n = (long)B * S * H * D; std::vector<__bf16> hq(n), hk(n), hv(n); std::vector<float> hs(H); std::mt19937 g(7); std::normal_distribution<float> nd(0, 1);
  for (long i = 0; i < n; ++i) { hq[i] = (__bf16)nd(g); hk[i] = (__bf16)nd(g); hv[i] = (__bf16)nd(g); } for (auto& x : hs) x = nd(g);
  __bf16 *dq, *dk, *dv, *dout; float *ds, *dl, *dref; CHECK(hipMalloc(&dq, n * 2)); CHECK(hipMalloc(&dk, n * 2)); CHECK(hipMalloc(&dv, n * 2)); CHECK(hipMalloc(&dout, n * 2)); CHECK(hipMalloc(&ds, H * 4)); CHECK(hipMalloc(&dl, (long)B * H * S * 4));
  CHECK(hipMemcpy(dq, hq.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dk, hk.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dv, hv.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(ds, hs.data(), H * 4, hipMemcpyHostToDevice));
  AttnArgs a{dq, dk, dv, dout, dl, ds, (long)S * H * D, (long)H * D, D, (long)S * H * D, (long)H * D, D, S, 1.0f / sqrtf((float)D)};
  dim3 grid((S + BM - 1) / BM, H, B);
  attn_fwd_bf16<<<grid, WAVES * 32>>>(a); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1); const int reps = S > 20000 ? 3 : 20;
  hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_bf16<<<grid, WAVES * 32>>>(a); hipEventRecord(e1); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms, e0, e1); ms /= reps;
  const double fl = 4.0 * B * H * (double)S * S * D;
  printf("attn_fwd_bf16 v1: B=%d H=%d S=%d D=%d: %.3f ms  %.1f TFLOPS\n", B, H, S, D, ms, fl / ms / 1e9);
  // v2
  const int Spad = (S + 63) / 64 * 64; __bf16* dvt; CHECK(hipMalloc(&dvt, (long)B * H * D * Spad * 2));
  transpose_v<<<dim3(Spad / 64, H, B), 256>>>(dv, dvt, S, Spad, H, (long)H * D, (long)S * H * D); CHECK(hipDeviceSynchronize());
  AttnArgs2 a2{dq, dk, dvt, dout, dl, ds, (long)S * H * D, (long)H * D, D, (long)H * D * Spad, (long)D * Spad, (long)S * H * D, (long)H * D, D, S, Spad, 1.0f / sqrtf((float)D)};
  dim3 grid2((S + BM2 - 1) / BM2, H, B);
  attn_fwd_bf16_v2<<<grid2, NT2>>>(a2); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
  hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_bf16_v2<<<grid2, NT2>>>(a2); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
  printf("attn_fwd_bf16 v2: %.3f ms  %.1f TFLOPS\n", ms, fl / ms / 1e9);
  hipEventRecord(e0); for (int r = 0; r < reps; ++r) transpose_v<<<dim3(Spad / 64, H, B), 256>>>(dv, dvt, S, Spad, H, (long)H * D, (long)S * H * D); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1);
  printf("  (separate V transpose: %.3f ms; fused into the QKV epilogue in the engine)\n", ms / reps);
  if (check) {
    CHECK(hipMalloc(&dref, n * 4)); attn_ref<<<dim3((S + 63) / 64, H, B), 64>>>(a, dref, H); CHECK(hipDeviceSynchronize());
    std::vector<float> ref(n); std::vector<__bf16> out(n); CHECK(hipMemcpy(ref.data(), dref, n * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost));
    double dd = 0, rr = 0, mx = 0; for (long i = 0; i < n; ++i) { double d = (double)(float)out[i] - ref[i]; dd += d * d; rr += (double)ref[i] * ref[i]; mx = std::max(mx, std::fabs(d)); }
    printf("vs fp32 reference: rel %.3e  maxabs %.3e\n", std::sqrt(dd / rr), mx); }
  return 0;
}
