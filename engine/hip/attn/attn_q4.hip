// benchmark + self-check for attn_q4_k.hpp (random inputs): iu4 layout probe, speed at a given shape, error vs fp32
#include "attn_q4_k.hpp"
#include <chrono>
using namespace aq4;
int main(int argc, char** argv) {
  const int S = argc > 1 ? atoi(argv[1]) : 4096, H = argc > 2 ? atoi(argv[2]) : 6, checkrows = argc > 3 ? atoi(argv[3]) : 256; const float qk_std = argc > 4 ? atof(argv[4]) : 1.0f;
  { std::vector<int8_t> A(16 * 32), Bm(32 * 16); std::vector<int> Dh(256), R(256, 0); std::mt19937 g(1); std::uniform_int_distribution<int> u(-7, 7); for (auto& x : A) x = u(g); for (auto& x : Bm) x = u(g);
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) for (int k = 0; k < 32; ++k) R[m * 16 + n] += (int)A[m * 32 + k] * Bm[k * 16 + n];
    int8_t *dA, *dB; int* dD; CHECK(hipMalloc(&dA, 512)); CHECK(hipMalloc(&dB, 512)); CHECK(hipMalloc(&dD, 1024)); CHECK(hipMemcpy(dA, A.data(), 512, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dB, Bm.data(), 512, hipMemcpyHostToDevice));
    iu4_probe<<<1, 32>>>(dA, dB, dD); CHECK(hipMemcpy(Dh.data(), dD, 1024, hipMemcpyDeviceToHost)); int bad = 0; for (int i = 0; i < 256; ++i) bad += Dh[i] != R[i];
    printf("iu4 wmma layout probe: %s (%d/256 mismatches)\n", bad ? "FAILED" : "ok", bad); if (bad) return 1; }
  const long n = (long)S * H * D, ts = (long)H * D; const int Spad = (S + 63) / 64 * 64; const float scale = 1.0f / sqrtf((float)D);
  std::vector<__bf16> hq(n), hk(n), hv(n); std::vector<float> hs(H), zero((size_t)H * D, 0.0f); std::mt19937 g(7); std::normal_distribution<float> nd(0, 1);
  for (long i = 0; i < n; ++i) { hq[i] = (__bf16)(nd(g) * qk_std); hk[i] = (__bf16)(nd(g) * qk_std); hv[i] = (__bf16)nd(g); } for (auto& x : hs) x = nd(g);
  __bf16 *dq, *dk, *dv, *dout; float *ds, *dz, *dsq, *dsinkq, *dksc, *dkb, *dl; uint8_t *dq4, *dk4; int8_t* dvt8; unsigned* dvm;
  CHECK(hipMalloc(&dq, n * 2)); CHECK(hipMalloc(&dk, n * 2)); CHECK(hipMalloc(&dv, n * 2)); CHECK(hipMalloc(&dout, n * 2)); CHECK(hipMalloc(&ds, H * 4)); CHECK(hipMalloc(&dz, (long)H * D * 4)); CHECK(hipMalloc(&dl, (long)H * S * 4));
  CHECK(hipMalloc(&dq4, (long)H * S * 64)); CHECK(hipMalloc(&dk4, (long)H * Spad * 64)); CHECK(hipMalloc(&dsq, (long)H * S * 4)); CHECK(hipMalloc(&dsinkq, (long)H * S * 4)); CHECK(hipMalloc(&dksc, (long)H * Spad * 4)); CHECK(hipMalloc(&dkb, (long)H * Spad * 4));
  CHECK(hipMalloc(&dvt8, (long)H * D * Spad)); CHECK(hipMalloc(&dvm, (long)H * D * 4));
  CHECK(hipMemcpy(dq, hq.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dk, hk.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dv, hv.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(ds, hs.data(), H * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dz, zero.data(), (long)H * D * 4, hipMemcpyHostToDevice));
  CHECK(hipMemset(dvm, 0, (long)H * D * 4)); aq8::vmax_kernel<<<dim3(64, H, 1), D>>>(dv, dvm, S, H, ts, n); aq8::quant_vt_i8<<<dim3(Spad / 64, H, 1), 256>>>(dv, dvm, dvt8, S, Spad, H, ts, n);
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1); float ms; const int reps = S > 20000 ? 3 : 20; float* dref = nullptr; std::vector<float> ref; std::vector<__bf16> out(n);
  for (int rot = 0; rot < 2; ++rot) {
    quant_q4<<<dim3((S + 7) / 8, H), 256>>>(dq, dz, dz, ds, dq4, dsq, dsinkq, S, H, ts, scale, rot); quant_k4<<<dim3(Spad / 8, H), 256>>>(dk, dz, dz, dk4, dksc, dkb, S, Spad, H, ts, scale, rot); CHECK(hipDeviceSynchronize());
    Args6 a{dq4, dk4, dsq, dsinkq, dksc, dkb, dvt8, dvm, ds, dout, dl, S, Spad, H, ts, scale}; dim3 grid((S + BM - 1) / BM, H);
    attn_fwd_q4<<<grid, NT>>>(a); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
    hipEventRecord(e0); for (int r = 0; r < reps; ++r) attn_fwd_q4<<<grid, NT>>>(a); hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1); ms /= reps;
    printf("attn_fwd_q4 (INT4 QK%s, u8xINT8 PV) H=%d S=%d: %.3f ms  %.1f TOPS-eq", rot ? " + Hadamard" : "", H, S, ms, 4.0 * H * (double)S * S * D / ms / 1e9);
    if (checkrows > 0) { const int rows = std::min(checkrows, S); if (!dref) { CHECK(hipMalloc(&dref, (long)rows * H * D * 4)); aq8::attn_ref<<<dim3((rows + 63) / 64, H, 1), 64>>>(dq, dk, dv, ds, dref, S, H, scale, rows); CHECK(hipDeviceSynchronize()); ref.resize((size_t)rows * H * D); CHECK(hipMemcpy(ref.data(), dref, ref.size() * 4, hipMemcpyDeviceToHost)); }
      CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost)); double dd = 0, rr = 0; for (size_t i = 0; i < ref.size(); ++i) { double d = (double)(float)out[i] - ref[i]; dd += d * d; rr += (double)ref[i] * ref[i]; } printf("  err %.2f%%", 100 * std::sqrt(dd / rr)); }
    printf("\n"); }
  return 0; }
