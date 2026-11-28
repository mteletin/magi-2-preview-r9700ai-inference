// Native INT4 GEMM (W4A4 math) vs INT8 GEMM core speed on gfx1201, same kernel structure (g8::gemm_i8_t, I4 flag), random operands.
// INT4 operands are packed two per byte, so K weights = K/2 bytes. Exactness of the INT4 path is checked against a host reference.
#include "gemm_i8_k.hpp"
#include <random>
#include <vector>
using namespace g8;
template <class F> static float time_ms(F f, int reps) { hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1); f(); CHECK(hipDeviceSynchronize()); hipEventRecord(e0); for (int r = 0; r < reps; ++r) f(); hipEventRecord(e1); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms, e0, e1); return ms / reps; }
int main(int argc, char** argv) {
  const int M = argc > 1 ? atoi(argv[1]) : 32768, N = argc > 2 ? atoi(argv[2]) : 3072, K = argc > 3 ? atoi(argv[3]) : 3072;  // K = number of weights per row
  std::mt19937 g(5); std::vector<int8_t> hx((size_t)M * K), hw((size_t)N * K); for (auto& v : hx) v = (int8_t)(g() & 0xFF); for (auto& v : hw) v = (int8_t)(g() & 0xFF);
  std::vector<float> ones(std::max(M, N) + 8, 1.0f);
  int8_t *dx, *dw; float *dxs, *dws; __bf16* dc; CHECK(hipMalloc(&dx, hx.size())); CHECK(hipMalloc(&dw, hw.size())); CHECK(hipMalloc(&dxs, ones.size() * 4)); CHECK(hipMalloc(&dws, ones.size() * 4)); CHECK(hipMalloc(&dc, (size_t)M * N * 2));
  CHECK(hipMemcpy(dx, hx.data(), hx.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(dxs, ones.data(), ones.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dws, ones.data(), ones.size() * 4, hipMemcpyHostToDevice));
  GemmArgs a8{dx, dw, dxs, dws, dc, M, N, K, N}, a4{dx, dw, dxs, dws, dc, M, N, K / 2, N};   // INT4: K/2 bytes hold K weights
  const double fl = 2.0 * M * N * (double)K;
  const float t8 = time_ms([&] { launch_gemm<2, 4, 8, 4, 0>(a8); }, 10), t4 = time_ms([&] { launch_gemm<2, 4, 8, 4, 1>(a4); }, 10);
  printf("M=%d N=%d K=%d weights: INT8 core %.3f ms (%.1f TOPS) | INT4 core %.3f ms (%.1f TOPS) | INT4 speedup %.2fx\n", M, N, K, t8, fl / t8 / 1e9, t4, fl / t4 / 1e9, t8 / t4);
  // exactness of the INT4 path (first 32 rows x 256 cols)
  launch_gemm<2, 4, 8, 4, 1>(a4); CHECK(hipDeviceSynchronize()); const int R = 32, C = std::min(N, 256); std::vector<__bf16> c((size_t)R * N); CHECK(hipMemcpy(c.data(), dc, c.size() * 2, hipMemcpyDeviceToHost)); long bad = 0;
  auto nib = [](int8_t b, int hi) { return hi ? (int)(b >> 4) : (int)((int8_t)(b << 4) >> 4); };
  for (int r = 0; r < R; ++r) for (int n = 0; n < C; ++n) { int acc = 0; for (int k = 0; k < K / 2; ++k) for (int h = 0; h < 2; ++h) acc += nib(hx[(size_t)r * (K / 2) + k], h) * nib(hw[(size_t)n * (K / 2) + k], h); bad += !((__bf16)(float)acc == c[(size_t)r * N + n]); }
  printf("INT4 path vs host nibble reference: %ld mismatches of %d\n", bad, R * C); return 0; }
