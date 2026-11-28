// CPU experiment: output error of full weight+activation formats on real MAGI-2 tensors (synthetic activations, A007).
// Reference = stored INT8 weights with float activations (what the fork's expert path computes, up to its hi/lo bf16 split).
// usage: combo_probe <ckpt_dir>   -> prints CSV
#include <cstdio>
#include <random>
#include <string>
#include "mref/gemm.hpp"
#include "mref/kitchen_formats.hpp"
#include "mref/safetensors.hpp"
using namespace mref;
struct T { std::vector<float> w; long N, K; bool expert; };
int main(int argc, char** argv) {
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); std::vector<T> ts;
  for (int L : {2, 20, 37}) for (const char* b : {"gate_proj", "up_proj", "down_proj"}) for (long e : {1L, 1500L, 2900L}) {
    std::string base = "block.layers." + std::to_string(L) + ".mlp.moe_mlp." + b; auto& w = ck.get(base + ".weight"); auto& s = ck.get(base + ".weight_scale");
    T t; t.N = w.shape[1]; t.K = w.shape[2]; t.expert = true; t.w.resize(t.N * t.K); dequantize_int8_rows((const int8_t*)w.data + e * t.N * t.K, (const float*)s.data + e * t.N, t.N, t.K, t.w.data()); ts.push_back(std::move(t)); }
  for (auto nm : {"block.layers.20.attention.linear_qkv", "block.layers.20.mlp.shared_expert_fc1", "block.layers.2.attention.linear_proj"}) {
    auto& w = ck.get(std::string(nm) + ".weight"); auto& s = ck.get(std::string(nm) + ".weight_scale"); T t; t.N = 512; t.K = w.shape[1]; t.expert = false; t.w.resize(t.N * t.K);
    dequantize_int8_rows((const int8_t*)w.data, (const float*)s.data, t.N, t.K, t.w.data()); ts.push_back(std::move(t)); }
  struct Cfg { const char* name; int wkind; int bits; int g; int akind; };  // wkind 0=stored int8, 1=kitchen wXa8, 2=int4 sym; akind 16/8/4(row)/41(g64)
  std::vector<Cfg> cfgs = {{"W8A16 (fork experts, ref)", 0, 8, 0, 16}, {"W8A8", 0, 8, 0, 8}, {"W6A8 g16", 1, 6, 16, 8}, {"W5A8 g16", 1, 5, 16, 8}, {"W4A8 g16 (kitchen default)", 1, 4, 16, 8},
    {"W4A8 g32", 1, 4, 32, 8}, {"W4A8 g64", 1, 4, 64, 8}, {"W3A8 g16", 1, 3, 16, 8}, {"W6A16 g16", 1, 6, 16, 16}, {"W4A16 g16", 1, 4, 16, 16},
    {"W4A4 (kitchen: act per-row)", 2, 4, 64, 4}, {"W4A4 act g64 (hypothetical)", 2, 4, 64, 41}};
  printf("config,act_mode,weight_err_experts,weight_err_dense,out_err_experts,out_err_dense\n");
  std::mt19937 rg(11); std::normal_distribution<float> nd(0, 1);
  for (auto& c : cfgs) for (int outl : {0, 1}) {
    double we[2] = {0, 0}, oe[2] = {0, 0}; int cnt[2] = {0, 0};
    for (auto& t : ts) { long N = t.N, K = t.K, M = 128; std::vector<float> wq(N * K);
      if (c.wkind == 0) wq = t.w; else if (c.wkind == 1) kitchen_wxa8(t.w.data(), N, K, c.g, c.bits, wq.data()); else int4_sym_groups(t.w.data(), N, K, c.g, wq.data());
      std::vector<float> x(M * K); for (auto& v : x) v = nd(rg); if (outl) for (int j = 0; j < (t.expert ? 4 : 8); ++j) { long ch = (j * 977 + 13) % K; for (long m = 0; m < M; ++m) x[m * K + ch] *= 30.f; }
      hadamard_rows(x.data(), M, K, 256);  // ConvRot online rotation (basis of stored weights)
      std::vector<float> xa(M * K);
      if (c.akind == 16) xa = x; else if (c.akind == 8) { std::vector<int8_t> q(M * K); std::vector<float> s(M); quantize_int8_rows(x.data(), M, K, q.data(), s.data()); dequantize_int8_rows(q.data(), s.data(), M, K, xa.data()); }
      else int4_sym_groups(x.data(), M, K, c.akind == 4 ? K : 64, xa.data());
      std::vector<float> yr(M * N), y(M * N); gemm_f32_nt(x.data(), t.w.data(), M, N, K, yr.data()); gemm_f32_nt(xa.data(), wq.data(), M, N, K, y.data());
      int i = t.expert ? 0 : 1; we[i] += compare(wq.data(), t.w.data(), N * K).rel; oe[i] += compare(y.data(), yr.data(), M * N).rel; ++cnt[i]; }
    printf("%s,%s,%.4f,%.4f,%.4f,%.4f\n", c.name, outl ? "gauss+outliers" : "gauss", 100 * we[0] / cnt[0], 100 * we[1] / cnt[1], 100 * oe[0] / cnt[0], 100 * oe[1] / cnt[1]); fflush(stdout); }
  return 0; }
