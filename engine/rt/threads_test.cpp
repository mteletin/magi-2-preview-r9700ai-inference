// Test of engine/rt/threads.cpp (our run-time behind `#pragma omp`): every iteration exactly once for each loop form the code
// base uses, barriers, regions inside regions, regions from several threads at once, argument passing, and the cost of starting
// a region. The same source also links against libomp, which gives the reference for the timings.
// Build (in the build image): scripts/build_threads_test.sh    Run: threads_test [quick]    (threads_micro.cpp: region cost by size)
#include <omp.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
static int fails = 0;
static void check(bool ok, const char* what) { if (!ok) { ++fails; printf("FAIL: %s\n", what); } }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// each of n iterations must run exactly once
static bool once(const std::vector<std::atomic<int>>& hit) { for (auto& h : hit) if (h.load() != 1) return false; return true; }
int main(int argc, char** argv) { const bool quick = argc > 1; const int T = omp_get_max_threads(); printf("max threads %d\n", T);
  for (long n : {0L, 1L, 2L, 5L, 23L, 24L, 25L, 47L, 1000L, 100003L}) { std::vector<std::atomic<int>> a(n), b(n), c(n), d(n), e(n);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) a[i]++;
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < n; ++i) b[i]++;
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < (int)n; ++i) c[i]++;
#pragma omp parallel for schedule(static, 7)
    for (long i = n - 1; i >= 0; --i) d[i]++;
#pragma omp parallel for schedule(guided)
    for (unsigned i = 0; i < (unsigned)n; i += 3) { e[i]++; if (i + 1 < n) e[i + 1]++; if (i + 2 < n) e[i + 2]++; }
    check(once(a) && once(b) && once(c) && once(d) && once(e), "simple loops"); }
  for (long h : {1L, 3L, 37L}) for (long w : {1L, 8L, 129L}) { std::vector<std::atomic<int>> a(h * w), b(h * w), c(h * w);
#pragma omp parallel for collapse(2)
      for (long y = 0; y < h; ++y) for (long x = 0; x < w; ++x) a[y * w + x]++;
#pragma omp parallel
      { std::vector<int> mine(8, 0);   // per-thread storage, as the engine's loops have
#pragma omp for collapse(2) schedule(dynamic, 1)
        for (long y = 0; y < h; ++y) for (long x = 0; x < w; ++x) { b[y * w + x]++; mine[x & 7]++; }
#pragma omp for schedule(static)
        for (long i = 0; i < h * w; ++i) c[i] += b[i].load();   // needs the barrier after the loop above: b must be complete
      }
      check(once(a) && once(b) && once(c), "collapse, two loops in one region with a barrier between them"); }
  { // regions inside regions run on their caller; the outer loop still covers everything
    const long n = 200; std::vector<std::atomic<long>> s(n);
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < n; ++i) { std::atomic<long> acc{0};
#pragma omp parallel for schedule(static)
      for (long k = 0; k <= i; ++k) acc += k;
      s[i] = acc.load(); }
    bool ok = true; for (long i = 0; i < n; ++i) ok = ok && s[i].load() == i * (i + 1) / 2; check(ok, "nested regions"); }
  { // many captured variables (each is one argument of the outlined function)
    long v0 = 1, v1 = 2, v2 = 3, v3 = 4, v4 = 5, v5 = 6, v6 = 7, v7 = 8, v8 = 9, v9 = 10, v10 = 11, v11 = 12, v12 = 13, v13 = 14, v14 = 15, v15 = 16, v16 = 17, v17 = 18, v18 = 19, v19 = 20, v20 = 21, v21 = 22; double f = 0.5; float g = 0.25f; std::atomic<long> sum{0}; std::atomic<int> bad{0};
#pragma omp parallel
    { const long mine = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21; if (mine != 253 || f != 0.5 || g != 0.25f) bad++; sum += mine; }
    check(bad.load() == 0 && sum.load() % 253 == 0 && sum.load() >= 253, "22 captured variables"); }
  { // if(false): the compiler calls the region directly, as a team of one
    std::atomic<int> cnt{0}; int nt = -1; volatile int zero = 0;
#pragma omp parallel if (zero)
    { cnt++; nt = omp_get_num_threads(); }
    check(cnt.load() == 1 && nt == 1, "if(false) region"); int inside = 0;
#pragma omp parallel
    {
#pragma omp for schedule(static)
      for (int i = 0; i < 1; ++i) inside = omp_get_num_threads(); }
    check(inside >= 1 && inside <= T, "team size"); printf("team size of a plain region: %d\n", inside); }
  { // several threads starting regions at the same time (the audio decoder beside the main job thread)
    const int R = 6, reps = quick ? 200 : 2000; std::vector<std::thread> th; std::atomic<int> bad{0};
    for (int r = 0; r < R; ++r) th.emplace_back([&, r] { for (int k = 0; k < reps; ++k) { const long n = 100 + (k * 7 + r) % 400; std::vector<std::atomic<int>> a(n); long total = 0;
#pragma omp parallel
          { long part = 0;
#pragma omp for schedule(dynamic, 1) nowait
            for (long i = 0; i < n; ++i) { a[i]++; part += i; }
#pragma omp barrier
#pragma omp atomic
            total += part; }
          if (!once(a) || total != n * (n - 1) / 2) bad++; } });
    for (auto& t : th) t.join(); check(bad.load() == 0, "regions from six threads at once"); }
  // cost of a region: empty, and a short loop, back to back and after pauses long enough for workers to go to sleep
  { const int N = quick ? 20000 : 200000; std::atomic<long> sink{0}; double t0 = now();
    for (int k = 0; k < N; ++k) {
#pragma omp parallel
      { sink.fetch_add(1, std::memory_order_relaxed); } }
    const double per = (now() - t0) / N; printf("empty region, back to back: %.2f us each\n", per * 1e6);
    std::vector<float> x(1 << 16, 1.0f); double acc = 0; t0 = now(); const int M = quick ? 2000 : 20000;
    std::vector<double> parts(T * 8, 0.0);   // one slot per thread (padded), filled through omp_get_thread_num
    for (int k = 0; k < M; ++k) {
#pragma omp parallel
      { double s = 0;
#pragma omp for schedule(static) nowait
        for (long i = 0; i < (long)x.size(); ++i) s += std::sqrt(x[i] + (float)k);
        parts[omp_get_thread_num() * 8] += s; } }
    for (double v : parts) acc += v;
    printf("region over 65,536 elements (sqrt + sum), back to back: %.1f us each (checksum %.6e)\n", (now() - t0) / M * 1e6, acc);
    double worst = 0, sum = 0; const int P = quick ? 20 : 100;
    for (int k = 0; k < P; ++k) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); t0 = now();
#pragma omp parallel
      { sink.fetch_add(1, std::memory_order_relaxed); }
      const double d = now() - t0; sum += d; worst = d > worst ? d : worst; }
    printf("empty region after 5 ms of quiet: %.1f us average, %.1f us worst\n", sum / P * 1e6, worst * 1e6); }
  printf("%s\n", fails ? "FAILED" : "OK"); return fails ? 1 : 0; }
