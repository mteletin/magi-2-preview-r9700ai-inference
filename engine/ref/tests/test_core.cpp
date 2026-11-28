#include <cstdio>
#include <random>
#include "mref/gemm.hpp"
using namespace mref;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL %s:%d  ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static std::vector<float> randn(size_t n, unsigned seed, float s = 1.f) { std::mt19937 g(seed); std::normal_distribution<float> d(0, s); std::vector<float> v(n); for (auto& x : v) x = d(g); return v; }

int main() {
  // 1. fast Hadamard == explicit matrix; 2. involution
  for (int n : {4, 16, 64, 256}) {
    auto H = hadamard_matrix(n); auto x = randn(n, n); std::vector<float> y(n, 0.f);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) y[i] += H[(size_t)i * n + j] * x[j];
    auto f = x; hadamard_group(f.data(), n);
    auto e = compare(f.data(), y.data(), n); CHECK(e.rel < 1e-5, "hadamard n=%d rel=%g", n, e.rel);
    hadamard_group(f.data(), n); e = compare(f.data(), x.data(), n); CHECK(e.rel < 1e-5, "involution n=%d rel=%g", n, e.rel);
    // orthonormal: norm preserved
    double nx = 0, nf = 0; auto g = x; hadamard_group(g.data(), n); for (int i = 0; i < n; ++i) { nx += x[i] * x[i]; nf += g[i] * g[i]; }
    CHECK(std::fabs(nx - nf) / nx < 1e-5, "norm n=%d", n); }
  // 3. int8 rowwise: ties-to-even and error bound
  { float x[4] = {2.5f * (1.f / 127), 3.5f * (1.f / 127), -2.5f * (1.f / 127), 1.0f};  // absmax 1 -> scale 1/127
    int8_t q[4]; float s; quantize_int8_rows(x, 1, 4, q, &s);
    CHECK(std::fabs(s - 1.f / 127) < 1e-9, "scale"); CHECK(q[0] == 2 && q[1] == 4 && q[2] == -2 && q[3] == 127, "ties-to-even got %d %d %d %d", q[0], q[1], q[2], q[3]); }
  { auto x = randn(64 * 256, 7); std::vector<int8_t> q(x.size()); std::vector<float> s(64), d(x.size());
    quantize_int8_rows(x.data(), 64, 256, q.data(), s.data()); dequantize_int8_rows(q.data(), s.data(), 64, 256, d.data());
    bool ok = true; for (int r = 0; r < 64; ++r) for (int k = 0; k < 256; ++k) ok &= std::fabs(d[r * 256 + k] - x[r * 256 + k]) <= s[r] * 0.5f * 1.0001f;
    CHECK(ok, "int8 error bound"); }
  // 4. int8 GEMM exact vs int64 naive
  { long M = 5, N = 7, K = 33; std::mt19937 g(1); std::uniform_int_distribution<int> d(-128, 127);
    std::vector<int8_t> A(M * K), W(N * K); for (auto& v : A) v = d(g); for (auto& v : W) v = d(g);
    std::vector<int32_t> C(M * N); gemm_i8_nt(A.data(), W.data(), M, N, K, C.data()); bool ok = true;
    for (long m = 0; m < M; ++m) for (long n = 0; n < N; ++n) { int64_t a = 0; for (long k = 0; k < K; ++k) a += (int64_t)A[m * K + k] * W[n * K + k]; ok &= (a == C[m * N + n]); }
    CHECK(ok, "int8 gemm exact"); }
  // 5. w8a16 (rotated basis) == truth (original basis); 6. w8a8 error small
  { long M = 32, K = 512, N = 48; int g = 256; auto w = randn(N * K, 3, 0.05f); hadamard_rows(w.data(), N, K, g);
    std::vector<int8_t> Wq(N * K); std::vector<float> ws(N); quantize_int8_rows(w.data(), N, K, Wq.data(), ws.data());
    auto x = randn(M * K, 4); std::vector<float> yt(M * N), y16(M * N), y8(M * N);
    convrot_linear_truth(x.data(), M, K, Wq.data(), ws.data(), N, g, yt.data());
    convrot_linear_w8a16(x.data(), M, K, Wq.data(), ws.data(), N, g, y16.data());
    convrot_linear_w8a8(x.data(), M, K, Wq.data(), ws.data(), N, g, y8.data());
    auto e16 = compare(y16.data(), yt.data(), M * N), e8 = compare(y8.data(), yt.data(), M * N);
    CHECK(e16.rel < 1e-5, "w8a16 vs truth rel=%g", e16.rel); CHECK(e8.rel < 0.03, "w8a8 vs truth rel=%g", e8.rel);
    printf("synthetic: w8a16 rel=%.2e  w8a8 rel=%.4f\n", e16.rel, e8.rel); }
  printf(fails ? "%d FAILED\n" : "all tests passed\n", fails); return fails ? 1 : 0;
}
