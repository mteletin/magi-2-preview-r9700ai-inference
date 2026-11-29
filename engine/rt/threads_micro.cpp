#include <omp.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() { const int M = 20000, T = omp_get_max_threads(); std::vector<double> parts(T * 8, 0.0); std::vector<float> x(1 << 16, 1.0f); std::atomic<long> sink{0};
  for (int rep = 0; rep < 2; ++rep) {
  double t0 = now(); for (int k = 0; k < M; ++k) {
#pragma omp parallel
    { parts[omp_get_thread_num() * 8] += 1; } }
  printf("A region + thread_num:                 %.2f us\n", (now() - t0) / M * 1e6);
  t0 = now(); for (int k = 0; k < M; ++k) {
#pragma omp parallel
    { double s = 0;
#pragma omp for schedule(static) nowait
      for (long i = 0; i < 24; ++i) s += 1;
      parts[omp_get_thread_num() * 8] += s; } }
  printf("B region + static loop of 24:          %.2f us\n", (now() - t0) / M * 1e6);
  for (long n : {1L << 10, 1L << 13, 1L << 16, 1L << 19}) { std::vector<float> y(n, 1.0f); t0 = now(); for (int k = 0; k < M; ++k) {
#pragma omp parallel
    { double s = 0;
#pragma omp for schedule(static) nowait
      for (long i = 0; i < n; ++i) s += std::sqrt(y[i] + (float)k);
      parts[omp_get_thread_num() * 8] += s; } }
  printf("C region + sqrt over %7ld elements:  %.2f us\n", n, (now() - t0) / M * 1e6); }
  t0 = now(); double s1 = 0; for (int k = 0; k < M; ++k) for (long i = 0; i < 2731; ++i) s1 += std::sqrt(x[i] + (float)k);
  printf("D one thread, 2731 elements:           %.2f us (%.0f)\n", (now() - t0) / M * 1e6, s1); }
  return 0; }
