// CPU experiment (level-1/2 sensitivity, synthetic activations): fake-quantise real expert banks to low bits and measure
// weight error and output error vs the stored INT8 weights. Quantisation is done in the stored (ConvRot-rotated) basis.
// usage: w4_probe <ckpt_dir> [experts_per_bank]
#include <cstdio>
#include <random>
#include <string>
#include "mref/gemm.hpp"
#include "mref/safetensors.hpp"
using namespace mref;
struct Cfg { const char* name; int bits; bool asym; int g; };
int main(int argc, char** argv) {
  if (argc < 2) return 2; int ne = argc > 2 ? atoi(argv[2]) : 8;
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json");
  const Cfg cfgs[] = {{"w4 sym g32", 4, false, 32}, {"w4 sym g64", 4, false, 64}, {"w4 asym g32", 4, true, 32}, {"w4 asym g64", 4, true, 64}, {"w4 asym g128", 4, true, 128}, {"w6 sym g64", 6, false, 64}, {"w3 asym g32", 3, true, 32}};
  const int ncfg = sizeof cfgs / sizeof cfgs[0];
  const int layers[] = {2, 5, 10, 15, 20, 25, 30, 35, 37};
  printf("%-5s %-9s", "layer", "bank"); for (auto& c : cfgs) printf(" | %-12s", c.name); printf("   (cells: output rel err %% / weight rel err %%; mean over %d experts)\n", ne);
  std::mt19937 rg(5); std::normal_distribution<float> nd(0, 1);
  for (int L : layers) for (const char* bank : {"gate_proj", "up_proj", "down_proj"}) {
    std::string base = "block.layers." + std::to_string(L) + ".mlp.moe_mlp." + bank;
    auto& w = ck.get(base + ".weight"); auto& s = ck.get(base + ".weight_scale");
    long E = w.shape[0], N = w.shape[1], K = w.shape[2];
    std::vector<double> oe(ncfg, 0), we(ncfg, 0);
    for (int i = 0; i < ne; ++i) {
      long e = (long)i * (E / ne) + 3; std::vector<float> wf(N * K), wq(N * K);
      dequantize_int8_rows((const int8_t*)w.data + e * N * K, (const float*)s.data + e * N, N, K, wf.data());
      long M = 128; std::vector<float> x(M * K), y(M * N), yq(M * N); for (auto& v : x) v = nd(rg);
      gemm_f32_nt(x.data(), wf.data(), M, N, K, y.data());
      for (int c = 0; c < ncfg; ++c) {
        fakequant_groups(wf.data(), N, K, cfgs[c].g, cfgs[c].bits, cfgs[c].asym, wq.data());
        gemm_f32_nt(x.data(), wq.data(), M, N, K, yq.data());
        oe[c] += compare(yq.data(), y.data(), M * N).rel; we[c] += compare(wq.data(), wf.data(), N * K).rel; } }
    printf("%-5d %-9s", L, bank); for (int c = 0; c < ncfg; ++c) printf(" | %5.2f / %5.2f", 100 * oe[c] / ne, 100 * we[c] / ne); printf("\n"); fflush(stdout); }
  return 0; }
