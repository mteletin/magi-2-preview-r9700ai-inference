// Runtime experiment E9: does streaming a layer's expert weights from pinned host RAM hide behind that layer's compute?
// One host thread per GPU. Per "layer" each GPU runs the real kernels at the 540p load of its TP4 share for a CFG pair:
//   INT8 attention (6 heads, 2 sequences of 57,651 tokens), fused routed experts (3 heads x 2 sequences, weights read from the
//   STREAMED buffer), dense W8A8 GEMMs (~24 ms); meanwhile the next layer's 755 MB of expert weights are copied host->device
//   into the other buffer on a second stream. Random data (timing only).
// usage: stream_test [layers=8] [gpus=4]
#include "../hip/attn/attn_q8_k.hpp"
#include "../hip/gemm/moe_i8_k.hpp"
#include <chrono>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <mutex>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr int S = 57651, HA = 6, HM = 3, TOPK = 6, E = 256;
constexpr size_t WGU_E = (size_t)moe8::GU_BLOCKS * moe8::GU_KB * moe8::BNR * moe8::KB, WD_E = (size_t)moe8::DN_KB * moe8::BNR * moe8::KB, HEAD_BYTES = (WGU_E + WD_E) * E, LAYER_BYTES = HEAD_BYTES * HM;
struct Result { double compute_ms = 0, stream_ms = 0, copy_ms = 0; };
static std::mutex pm;
static void worker(int dev, int layers, const int8_t* const* host_w, int nhost, Result* res, int* go, int nthreads) {
  CHECK(hipSetDevice(dev)); hipStream_t sc, sx; CHECK(hipStreamCreate(&sc)); CHECK(hipStreamCreate(&sx));
  std::mt19937 rg(100 + dev); auto rnd8 = [&](size_t n) { std::vector<int8_t> v(n); for (size_t i = 0; i < n; i += 8) { uint64_t r = rg(); r = r * 0x9E3779B97F4A7C15ull; memcpy(&v[i], &r, std::min<size_t>(8, n - i)); } return v; };
  auto up = [&](const void* h, size_t n) { void* d; CHECK(hipMalloc(&d, n)); CHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; };
  // attention operands (B = 2 sequences)
  const int B = 2, Spad = (S + 63) / 64 * 64; const long bh = (long)B * HA;
  auto q8h = rnd8((size_t)bh * S * 128), k8h = rnd8((size_t)bh * Spad * 128), v8h = rnd8((size_t)bh * 128 * Spad);
  std::vector<float> ones((size_t)bh * Spad, 0.01f), sinks(HA, 0.0f); std::vector<unsigned> vmax((size_t)bh * 128, 0x3F800000u /* bits of 1.0f */);
  aq8::Args4 a4{(const int8_t*)up(q8h.data(), q8h.size()), (const int8_t*)up(k8h.data(), k8h.size()), (const float*)up(ones.data(), (size_t)bh * S * 4), (const float*)up(ones.data(), (size_t)bh * (Spad / 16) * 4), (const int8_t*)up(v8h.data(), v8h.size()), (const unsigned*)up(vmax.data(), vmax.size() * 4), (const float*)up(sinks.data(), HA * 4), nullptr, nullptr, S, Spad, HA, (long)S * HA * 128, (long)HA * 128, 1.0f / sqrtf(128.0f)};
  CHECK(hipMalloc(&a4.o, (size_t)B * S * HA * 128 * 2));
  // expert operands: uniform synthetic routing, one sequence (run twice), tables shared by the 3 heads
  const int B6 = moe8f::BMR; std::vector<int> cnt(E, 0), sel((size_t)S * TOPK); for (int t = 0; t < S; ++t) for (int k = 0; k < TOPK; ++k) { int e; bool dup; do { e = (int)(rg() % E); dup = false; for (int j = 0; j < k; ++j) dup |= sel[(size_t)t * TOPK + j] == e; } while (dup); sel[(size_t)t * TOPK + k] = e; ++cnt[e]; }
  std::vector<int> te, eb(E), fl(E, 0); int nt = 0; for (int e = 0; e < E; ++e) { eb[e] = nt * B6; const int k = (cnt[e] + B6 - 1) / B6; for (int i = 0; i < k; ++i) te.push_back(e); nt += k; }
  const long Rp = (long)nt * B6; std::vector<int> ga(Rp, -1), iv((size_t)S * TOPK); std::vector<float> pb(Rp, 0.8f); for (int t = 0; t < S; ++t) for (int k = 0; k < TOPK; ++k) { const int e = sel[(size_t)t * TOPK + k]; const int r = eb[e] + fl[e]++; ga[r] = t; iv[(size_t)t * TOPK + k] = r; }
  auto xqh = rnd8((size_t)S * 256); std::vector<float> small((size_t)E * 1280, 1e-4f), sxs(S, 0.02f);
  int8_t* wbuf[2]; CHECK(hipMalloc(&wbuf[0], LAYER_BYTES)); CHECK(hipMalloc(&wbuf[1], LAYER_BYTES)); CHECK(hipMemcpy(wbuf[0], host_w[0], LAYER_BYTES, hipMemcpyHostToDevice));
  moe8f::FArgs fa{(const int8_t*)up(xqh.data(), xqh.size()), (const int*)up(ga.data(), (size_t)Rp * 4), nullptr, nullptr, (const float*)up(sxs.data(), (size_t)S * 4), (const float*)up(small.data(), small.size() * 4), (const float*)up(small.data(), small.size() * 4), (const float*)up(small.data(), (size_t)E * 256 * 4), (const float*)up(pb.data(), (size_t)Rp * 4), (const int*)up(te.data(), (size_t)nt * 4), nullptr, 0};
  CHECK(hipMalloc(&fa.y, (size_t)Rp * 256 * 2)); int* dinv = (int*)up(iv.data(), iv.size() * 4); __bf16* dout; CHECK(hipMalloc(&dout, (size_t)S * 256 * 2));
  // dense GEMM operands: M = 2 sequences, N = 2304 (a quarter of qkv), K = 3072, tiled
  const int M = 2 * S, N = 2304, K = 3072; const long MT = (long)((M + 255) / 256) * 256; auto xt = rnd8((size_t)MT * K), wt = rnd8((size_t)N * K); std::vector<float> gs(std::max(M, N) + 8, 1e-3f);
  g8::GemmArgs gg{(const int8_t*)up(xt.data(), xt.size()), (const int8_t*)up(wt.data(), wt.size()), (const float*)up(gs.data(), gs.size() * 4), (const float*)up(gs.data(), gs.size() * 4), nullptr, M, N, K, N}; CHECK(hipMalloc(&gg.c, (size_t)M * N * 2));
  auto layer = [&](int cur) {
    aq8::attn_fwd_q8v5<<<dim3((S + aq8::BM - 1) / aq8::BM, HA, B), aq8::NT, 0, sc>>>(a4);
    for (int seq = 0; seq < 2; ++seq) for (int h = 0; h < HM; ++h) { moe8f::FArgs f = fa; f.wgu = wbuf[cur] + (size_t)h * HEAD_BYTES; f.wd = f.wgu + WGU_E * E; moe8f::moe_fused<<<nt, moe8f::NTH, 0, sc>>>(f); moe8::moe_scatter<<<(S + 7) / 8, 256, 0, sc>>>(fa.y, dinv, dout, S, TOPK, 256); }
    for (int r = 0; r < 3; ++r) g8::gemm_i8_v3<4, 4, 4, 4, 0, 0, 1><<<dim3((N + 255) / 256, (M + 255) / 256), 512, 0, sc>>>(gg); };
  layer(0); CHECK(hipStreamSynchronize(sc)); CHECK(hipGetLastError());
  for (int mode = 0; mode < 2; ++mode) {   // 0 = compute only, 1 = compute + streaming of the next layer's weights
    { std::unique_lock<std::mutex> lk(pm); ++go[mode]; } while (true) { std::unique_lock<std::mutex> lk(pm); if (go[mode] >= nthreads) break; lk.unlock(); std::this_thread::yield(); }
    const double t0 = now(); double copy = 0; int cur = 0;
    for (int L = 0; L < layers; ++L) { double c0 = 0;
      if (mode == 1) { c0 = now(); CHECK(hipMemcpyAsync(wbuf[cur ^ 1], host_w[(L + 1) % nhost], LAYER_BYTES, hipMemcpyHostToDevice, sx)); }
      layer(cur); CHECK(hipStreamSynchronize(sc));
      if (mode == 1) { CHECK(hipStreamSynchronize(sx)); copy += now() - c0; cur ^= 1; } }
    const double ms = (now() - t0) * 1e3 / layers; if (mode == 0) res->compute_ms = ms; else { res->stream_ms = ms; res->copy_ms = copy * 1e3 / layers; } }
}
int main(int argc, char** argv) {
  const int layers = argc > 1 ? atoi(argv[1]) : 8, ng = argc > 2 ? atoi(argv[2]) : 4; const int nhost = 3;
  printf("per-GPU layer load: attention 6 heads x 2 x %d tokens, experts 3 heads x 2 seq, 3 dense GEMMs; expert weights per layer per GPU: %.0f MB\n", S, LAYER_BYTES / 1e6);
  std::vector<std::vector<int8_t*>> hw(ng); std::mt19937_64 rg(1);
  for (int g = 0; g < ng; ++g) for (int i = 0; i < nhost; ++i) { void* p; CHECK(hipHostMalloc(&p, LAYER_BYTES, hipHostMallocDefault)); uint64_t* q = (uint64_t*)p; for (size_t j = 0; j < LAYER_BYTES / 8; ++j) q[j] = rg(); hw[g].push_back((int8_t*)p); }
  for (int n : {1, ng}) { if (n > ng) continue; std::vector<Result> res(n); int go[2] = {0, 0}; std::vector<std::thread> th;
    for (int g = 0; g < n; ++g) th.emplace_back(worker, g, layers, (const int8_t* const*)hw[g].data(), nhost, &res[g], go, n); for (auto& t : th) t.join();
    printf("%d GPU%s concurrently:\n", n, n > 1 ? "s" : "");
    for (int g = 0; g < n; ++g) printf("  gpu%d: layer compute %.1f ms | with streaming %.1f ms (%+.1f%%) | copy issue->done %.1f ms (%.1f GB/s if the copy alone)\n", g, res[g].compute_ms, res[g].stream_ms, 100 * (res[g].stream_ms / res[g].compute_ms - 1), res[g].copy_ms, LAYER_BYTES / 1e9 / (res[g].copy_ms / 1e3)); }
  return 0; }
