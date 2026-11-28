// Native INT8 GEMM benchmark + exactness check vs the naive reference. usage: gemm_bench [M N K] [reps]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <omp.h>
#include "mref/gemm.hpp"
#include "mref/gemm_avx2.hpp"
using namespace mref;
template <class F> static double best_ms(F f, int reps) { double b = 1e30; for (int i = 0; i < reps; ++i) { auto t = std::chrono::steady_clock::now(); f(); b = std::min(b, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count()); } return b; }
int main(int argc, char** argv) {
  struct S { long M, N, K; }; std::vector<S> shapes = {{1024, 3072, 3072}, {1024, 1280, 256}, {1024, 256, 1280}, {4096, 1280, 256}, {2048, 9216, 3072}};
  if (argc >= 4) shapes = {{atol(argv[1]), atol(argv[2]), atol(argv[3])}}; int reps = argc > 4 ? atoi(argv[4]) : 5;
  printf("threads=%d\n%-22s %10s %10s %9s %9s %s\n", omp_get_max_threads(), "M x N x K", "naive ms", "avx2 ms", "avx2 GOPS", "speedup", "exact");
  for (auto s : shapes) { std::mt19937 g(1); std::uniform_int_distribution<int> d(-128, 127); std::vector<int8_t> A(s.M * s.K), W(s.N * s.K); for (auto& v : A) v = d(g); for (auto& v : W) v = d(g);
    std::vector<int32_t> c0(s.M * s.N), c1(s.M * s.N); double tn = best_ms([&] { gemm_i8_nt(A.data(), W.data(), s.M, s.N, s.K, c0.data()); }, 2), ta = best_ms([&] { gemm_i8_nt_avx2(A.data(), W.data(), s.M, s.N, s.K, c1.data()); }, reps);
    double gops = 2.0 * s.M * s.N * s.K / (ta * 1e6); printf("%5ld x %5ld x %5ld    %10.1f %10.1f %9.1f %8.1fx %s\n", s.M, s.N, s.K, tn, ta, gops, tn / ta, c0 == c1 ? "bit-exact" : "MISMATCH"); }
  return 0; }
