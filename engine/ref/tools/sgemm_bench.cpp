// fp32 GEMM: native packed AVX2 kernel vs naive double reference (accuracy) and timing on MAGI-2 shapes.
#include <chrono>
#include <cstdio>
#include <random>
#include <omp.h>
#include "mref/gemm.hpp"
#include "mref/sgemm_avx2.hpp"
using namespace mref;
int main() {
  struct S { long M, N, K; }; std::vector<S> shapes = {{1024, 3072, 3072}, {4096, 9216, 3072}, {4096, 3072, 8192}, {512, 1280, 256}, {128, 256, 1280}, {4096, 24, 12288}};
  printf("threads=%d\n%-22s %10s %9s %12s\n", omp_get_max_threads(), "M x N x K", "native ms", "GFLOPS", "rel err vs f64");
  for (auto s : shapes) { std::mt19937 g(3); std::normal_distribution<float> d(0, 1); std::vector<float> A(s.M * s.K), B(s.N * s.K), C(s.M * s.N), R(s.M * s.N);
    for (auto& v : A) v = d(g); for (auto& v : B) v = d(g); PackedB P = pack_b(B.data(), s.N, s.K);
    double best = 1e30; for (int r = 0; r < 5; ++r) { auto t = std::chrono::steady_clock::now(); sgemm_packed(A.data(), s.K, s.M, P, C.data(), s.N); best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count()); }
    long Mc = std::min<long>(s.M, 64); gemm_f32_nt(A.data(), B.data(), Mc, s.N, s.K, R.data());
    printf("%5ld x %5ld x %5ld    %10.2f %9.1f %12.2e\n", s.M, s.N, s.K, best, 2.0 * s.M * s.N * s.K / (best * 1e6), compare(C.data(), R.data(), Mc * s.N).rel); }
  return 0; }
