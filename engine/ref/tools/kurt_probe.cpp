// Excess kurtosis (Gaussian = 0) of real weights in the stored (rotated) basis vs the original basis (after un-rotating).
#include <cmath>
#include <cstdio>
#include <string>
#include "mref/gemm.hpp"
#include "mref/safetensors.hpp"
using namespace mref;
static double kurt(const std::vector<float>& v) { double m = 0, s2 = 0, s4 = 0; for (float x : v) m += x; m /= v.size(); for (float x : v) { double d = x - m; s2 += d * d; s4 += d * d * d * d; } s2 /= v.size(); s4 /= v.size(); return s4 / (s2 * s2) - 3.0; }
static double rowcrest(const std::vector<float>& w, long N, long K) { double acc = 0; for (long n = 0; n < N; ++n) { double am = 0, s = 0; for (long k = 0; k < K; ++k) { am = std::max<double>(am, std::fabs(w[n*K+k])); s += (double)w[n*K+k]*w[n*K+k]; } acc += am / std::sqrt(s / K); } return acc / N; }
int main(int argc, char** argv) {
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json");
  struct Item { std::string name; bool bank; };
  for (Item it : {Item{"block.layers.2.attention.linear_qkv", false}, Item{"block.layers.20.attention.linear_proj", false}, Item{"block.layers.20.mlp.shared_expert_fc1", false}, Item{"block.layers.20.mlp.moe_mlp.gate_proj", true}, Item{"block.layers.20.mlp.moe_mlp.down_proj", true}}) {
    auto& w = ck.get(it.name + ".weight"); auto& s = ck.get(it.name + ".weight_scale");
    long E = it.bank ? 1 : 1, N = it.bank ? w.shape[1] : w.shape[0], K = it.bank ? w.shape[2] : w.shape[1]; (void)E;
    long take = it.bank ? N : std::min<long>(N, 512);  // first `take` rows (one expert for banks)
    std::vector<float> rot(take * K), orig;
    dequantize_int8_rows((const int8_t*)w.data, (const float*)s.data, take, K, rot.data());
    orig = rot; hadamard_rows(orig.data(), take, K, 256);
    printf("%-42s stored(rotated): kurt=%7.3f crest=%5.2f | original basis: kurt=%7.3f crest=%5.2f\n", it.name.c_str(), kurt(rot), rowcrest(rot, take, K), kurt(orig), rowcrest(orig, take, K)); }
  return 0; }
