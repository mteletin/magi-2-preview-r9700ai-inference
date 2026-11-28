// CPU experiment: run real MAGI-2 INT8-ConvRot layers through the reference ops and measure what activation INT8 adds.
// usage: layer_probe <ckpt_dir>
#include <chrono>
#include <cstdio>
#include <random>
#include "mref/gemm.hpp"
#include "mref/safetensors.hpp"
using namespace mref;
static std::vector<float> acts(long M, long K, unsigned seed, int outlier_ch, float outlier_gain) {
  std::mt19937 g(seed); std::normal_distribution<float> d(0, 1); std::vector<float> x(M * K); for (auto& v : x) v = d(g);
  for (int c = 0; c < outlier_ch; ++c) { long ch = (c * 977 + 13) % K; for (long m = 0; m < M; ++m) x[m * K + ch] *= outlier_gain; }
  return x; }
static void run(const char* label, const int8_t* Wq, const float* ws, long N, long K, int group, long M, int och, float og) {
  auto x = acts(M, K, 42, och, og); std::vector<float> yt(M * N), y16(M * N), y8(M * N);
  auto t0 = std::chrono::steady_clock::now();
  convrot_linear_truth(x.data(), M, K, Wq, ws, N, group, yt.data());
  convrot_linear_w8a16(x.data(), M, K, Wq, ws, N, group, y16.data());
  convrot_linear_w8a8(x.data(), M, K, Wq, ws, N, group, y8.data());
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  auto e16 = compare(y16.data(), yt.data(), M * N), e8 = compare(y8.data(), yt.data(), M * N);
  printf("%-34s N=%-5ld K=%-5ld M=%-4ld outliers=%d x%-4.0f | w8a16 rel=%.2e | w8a8 rel=%.4f cos=%.6f  (%.1fs)\n", label, N, K, M, och, og, e16.rel, e8.rel, e8.cos, s); }
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: layer_probe <ckpt_dir>\n"); return 2; }
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json");
  // dense: layer 2 attention.linear_proj [3072,3072], and mlp.shared_expert_fc1 [2560,3072]
  for (const char* base : {"block.layers.2.attention.linear_proj", "block.layers.20.mlp.shared_expert_fc1", "block.layers.20.attention.linear_qkv"}) {
    auto& w = ck.get(std::string(base) + ".weight"); auto& s = ck.get(std::string(base) + ".weight_scale");
    long N = w.shape[0], K = w.shape[1]; if (s.dtype != "F32" || s.numel() != N) { printf("%s: unexpected scale %s %ld\n", base, s.dtype.c_str(), (long)s.numel()); continue; }
    for (auto og : {1.f, 30.f}) run(base, (const int8_t*)w.data, (const float*)s.data, N, K, 256, 128, og > 1 ? 8 : 0, og); }
  // one expert slice: gate_proj bank [E, 1280, 256] -> expert 5 of layer 20
  { auto& w = ck.get("block.layers.20.mlp.moe_mlp.gate_proj.weight"); auto& s = ck.get("block.layers.20.mlp.moe_mlp.gate_proj.weight_scale");
    long E = w.shape[0], N = w.shape[1], K = w.shape[2]; printf("expert bank shape [%ld,%ld,%ld] scale numel=%ld dtype=%s\n", E, N, K, (long)s.numel(), s.dtype.c_str());
    if (s.numel() == E * N) for (long e : {0L, 5L, 1500L}) { char lb[64]; snprintf(lb, sizeof lb, "gate_proj expert %ld", e);
      for (auto og : {1.f, 30.f}) run(lb, (const int8_t*)w.data + e * N * K, (const float*)s.data + e * N, N, K, 256, 256, og > 1 ? 4 : 0, og); } }
  return 0; }
