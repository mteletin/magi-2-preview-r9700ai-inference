// 4-GPU exchange micro-benchmark for the TP4 engine: every rank owns a source slice and pulls the other three ranks' slices.
// Variants: (p2p) hipMemcpy DeviceToDevice straight from the peer's device buffer, (peer) hipMemcpyPeer, (host) download to host
// memory then upload from it (pageable malloc), (pin) the same with hipHostMalloc memory. Four host threads in lockstep.
// usage: gather_test [MB per slice = 44] [rounds = 20]
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
struct Barrier { std::mutex m; std::condition_variable cv; int n, waiting = 0; long gen = 0; explicit Barrier(int k) : n(k) {}
  void wait() { std::unique_lock<std::mutex> l(m); const long g = gen; if (++waiting == n) { waiting = 0; ++gen; cv.notify_all(); } else cv.wait(l, [&] { return gen != g; }); } };
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
__global__ void fill(unsigned* p, long n, unsigned seed) { const long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] = (unsigned)i * 2654435761u + seed; }
int main(int argc, char** argv) {
  const size_t MB = argc > 1 ? atol(argv[1]) : 44, nb = MB << 20; const int rounds = argc > 2 ? atoi(argv[2]) : 20, NR = 4; int nd = 0; CHECK(hipGetDeviceCount(&nd)); if (nd < NR) { printf("need 4 devices, have %d\n", nd); return 1; }
  unsigned* src[NR]; unsigned* dst[NR][NR]; void* hostp[NR]; void* hostpin[NR];
  for (int r = 0; r < NR; ++r) { CHECK(hipSetDevice(r)); CHECK(hipMalloc(&src[r], nb)); for (int s = 0; s < NR; ++s) CHECK(hipMalloc(&dst[r][s], nb)); fill<<<(unsigned)((nb / 4 + 255) / 256), 256>>>(src[r], nb / 4, 1000u * r); CHECK(hipDeviceSynchronize());
    hostp[r] = aligned_alloc(4096, nb); memset(hostp[r], 0, nb); CHECK(hipHostMalloc(&hostpin[r], nb, 0)); }
  for (int a = 0; a < NR; ++a) for (int b = 0; b < NR; ++b) { int ok = 0; hipDeviceCanAccessPeer(&ok, a, b); if (a != b && !ok) printf("device %d cannot access peer %d\n", a, b); }
  const char* names[6] = {"p2p  hipMemcpy DeviceToDevice (pull)", "peer hipMemcpyPeer (pull)", "host pageable: D2H then 3x H2D", "host pinned:   D2H then 3x H2D", "host pinned, 3 uploads at once (3 streams)", "host pageable, 3 uploads at once (3 streams)"};
  hipStream_t str[NR][3]; for (int r = 0; r < NR; ++r) { CHECK(hipSetDevice(r)); for (int k = 0; k < 3; ++k) CHECK(hipStreamCreateWithFlags(&str[r][k], hipStreamNonBlocking)); }
  for (int variant = 0; variant < 6; ++variant) { Barrier B(NR); std::vector<double> tms(NR, 0); std::atomic<int> fails{0};
    auto body = [&](int r) { CHECK(hipSetDevice(r));
      for (int it = -1; it < rounds; ++it) { B.wait(); const double t0 = now_ms();
        if (variant >= 2) { void* h = (variant == 2 || variant == 5) ? hostp[r] : hostpin[r]; CHECK(hipMemcpy(h, src[r], nb, hipMemcpyDeviceToHost)); B.wait(); }
        if (variant >= 4) { int k = 0; for (int s = 0; s < NR; ++s) if (s != r) { CHECK(hipMemcpyAsync(dst[r][s], variant == 5 ? hostp[s] : hostpin[s], nb, hipMemcpyHostToDevice, str[r][k])); ++k; } for (int q = 0; q < 3; ++q) CHECK(hipStreamSynchronize(str[r][q])); } else
        for (int s = 0; s < NR; ++s) { if (s == r) continue; hipError_t e;
          if (variant == 0) e = hipMemcpy(dst[r][s], src[s], nb, hipMemcpyDeviceToDevice); else if (variant == 1) e = hipMemcpyPeer(dst[r][s], r, src[s], s, nb); else e = hipMemcpy(dst[r][s], variant == 2 ? hostp[s] : hostpin[s], nb, hipMemcpyHostToDevice);
          if (e != hipSuccess) { if (!fails++) fprintf(stderr, "  copy failed: %s\n", hipGetErrorString(e)); } }
        CHECK(hipDeviceSynchronize()); B.wait(); CHECK(hipDeviceSynchronize()); B.wait();   // copies may be queued on either side: both devices drained before the round counts as done
        if (it >= 0) tms[r] += now_ms() - t0; } };
    std::vector<std::thread> th; for (int r = 0; r < NR; ++r) th.emplace_back(body, r); for (auto& t : th) t.join();
    // verify one destination per rank
    long bad = 0; for (int r = 0; r < NR; ++r) { CHECK(hipSetDevice(r)); const int s = (r + 1) % NR; std::vector<unsigned> h(1 << 16); CHECK(hipMemcpy(h.data(), dst[r][s] + (nb / 4 - h.size()), h.size() * 4, hipMemcpyDeviceToHost)); for (size_t i = 0; i < h.size(); ++i) bad += h[i] != (unsigned)(nb / 4 - h.size() + i) * 2654435761u + 1000u * s; }
    double worst = 0; for (double t : tms) worst = std::max(worst, t / rounds);
    printf("%-40s %4zu MB slices: %7.2f ms per all-gather (3 pulls per rank, all 4 ranks at once) = %5.1f GB/s into each rank%s%s\n", names[variant], MB, worst, 3.0 * nb / 1e9 / (worst / 1000), fails ? "  [COPY ERRORS]" : "", bad ? "  [DATA MISMATCH]" : "");
    for (int r = 0; r < NR; ++r) { CHECK(hipSetDevice(r)); for (int s = 0; s < NR; ++s) CHECK(hipMemset(dst[r][s], 0, 1 << 20)); } }
  return 0; }
