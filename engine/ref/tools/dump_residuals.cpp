// Dump quantisation residuals (stored INT8 basis minus emulated low-bit) as raw float32 for spectral analysis.
#include <cstdio>
#include <string>
#include "mref/gemm.hpp"
#include "mref/kitchen_formats.hpp"
#include "mref/safetensors.hpp"
using namespace mref;
int main(int argc, char** argv) {
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); std::string out = argv[2];
  struct It { std::string name; bool bank; long e; std::string tag; };
  for (It it : {It{"block.layers.20.mlp.moe_mlp.gate_proj", true, 700, "exp_gate"}, It{"block.layers.20.mlp.moe_mlp.down_proj", true, 700, "exp_down"}, It{"block.layers.20.attention.linear_qkv", false, 0, "dense_qkv"}}) {
    auto& w = ck.get(it.name + ".weight"); auto& s = ck.get(it.name + ".weight_scale");
    long N = it.bank ? w.shape[1] : 1024, K = it.bank ? w.shape[2] : w.shape[1];
    std::vector<float> wf(N * K), wq(N * K); dequantize_int8_rows((const int8_t*)w.data + it.e * N * K, (const float*)s.data + it.e * N, N, K, wf.data());
    for (int bits : {4, 6}) { kitchen_wxa8(wf.data(), N, K, 16, bits, wq.data()); for (long i = 0; i < N * K; ++i) wq[i] = wf[i] - wq[i];
      std::string fn = out + "/" + it.tag + "_w" + std::to_string(bits) + "_" + std::to_string(N) + "x" + std::to_string(K) + ".f32";
      FILE* f = fopen(fn.c_str(), "wb"); fwrite(wq.data(), 4, N * K, f); fclose(f); }
    std::string fn = out + "/" + it.tag + "_weight_" + std::to_string(N) + "x" + std::to_string(K) + ".f32"; FILE* f = fopen(fn.c_str(), "wb"); fwrite(wf.data(), 4, N * K, f); fclose(f); }
  return 0; }
