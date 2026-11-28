// (1) expert-like small GEMMs run single-threaded per expert inside an outer parallel loop (how the MoE path will use it)
// (2) large-shape variant: one task per 48-row block, A packed once per k-block and reused across all column panels.
#include <chrono>
#include <cstdio>
#include <random>
#include <omp.h>
#include "mref/sgemm_avx2.hpp"
using namespace mref;
static void sgemm_rowtask(const float* A, long lda, long M, const PackedB& B, float* C, long ldc, long MB) {
  const long K = B.K, mt = (M + MB - 1) / MB;
#pragma omp parallel
  { std::vector<float> abuf(sg::KC * MB + 64); float* ap = (float*)(((uintptr_t)abuf.data() + 31) & ~(uintptr_t)31);
#pragma omp for schedule(dynamic, 1)
    for (long ti = 0; ti < mt; ++ti) { const long m0b = ti * MB, m1b = std::min(M, m0b + MB);
      for (long k0 = 0; k0 < K; k0 += sg::KC) { const long kc = std::min(sg::KC, K - k0); const bool acc = k0 > 0;
        for (long m0 = m0b; m0 < m1b; m0 += 6) sg::pack_a6(A, lda, M, m0, k0, kc, ap + (m0 - m0b) / 6 * kc * 6);
        for (long pn = 0; pn < B.panels(); ++pn) { const int nr = (int)std::min<long>(16, B.N - pn * 16); const float* bp = B.p.data() + pn * K * 16 + k0 * 16;
          for (long m0 = m0b; m0 < m1b; m0 += 6) sg::ukernel(kc, ap + (m0 - m0b) / 6 * kc * 6, bp, C + m0 * ldc + pn * 16, ldc, (int)std::min<long>(6, M - m0), nr, acc); } } } } }
int main() {
  std::mt19937 g(3); std::normal_distribution<float> d(0, 1);
  { // (1) 288 independent experts of M=115 tokens: gate (1280x256) then down (256x1280)
    const long E = 288, M = 115; std::vector<float> A(M * 256), H(M * 1280); for (auto& v : A) v = d(g); for (auto& v : H) v = d(g);
    std::vector<int8_t> qg(1280 * 256), qd(256 * 1280); std::vector<float> s1(1280, 0.01f), s2(256, 0.01f); for (auto& v : qg) v = (int8_t)(g() % 255 - 127); for (auto& v : qd) v = (int8_t)(g() % 255 - 127);
    double best = 1e30; for (int r = 0; r < 3; ++r) { auto t = std::chrono::steady_clock::now();
#pragma omp parallel
      { PackedB P; std::vector<float> abuf, C(M * 1280);
#pragma omp for schedule(dynamic, 1)
        for (long e = 0; e < E; ++e) { pack_b_i8_into(qg.data(), s1.data(), 1280, 256, P); sgemm_packed_st(A.data(), 256, M, P, C.data(), 1280, false, abuf);
          pack_b_i8_into(qd.data(), s2.data(), 256, 1280, P); sgemm_packed_st(H.data(), 1280, M, P, C.data(), 256, false, abuf); } }
      best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count()); }
    double fl = 2.0 * E * M * (1280.0 * 256 * 2); printf("experts: %ld x (115x1280x256 + 115x256x1280) incl. int8->fp32 packing: %.1f ms, %.1f GFLOPS\n", E, best, fl / (best * 1e6)); }
  for (long MB : {48L, 96L, 192L}) { const long M = 4096, N = 9216, K = 3072; std::vector<float> A(M * K), B(N * K), C(M * N); for (auto& v : A) v = d(g); for (auto& v : B) v = d(g); PackedB P = pack_b(B.data(), N, K);
    double best = 1e30; for (int r = 0; r < 3; ++r) { auto t = std::chrono::steady_clock::now(); sgemm_rowtask(A.data(), K, M, P, C.data(), N, MB); best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count()); }
    printf("row-task MB=%3ld  4096x9216x3072: %.1f ms  %.1f GFLOPS\n", MB, best, 2.0 * M * N * K / (best * 1e6)); }
  return 0; }
