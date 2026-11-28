// CPU experiment: 4-bit FLOAT weight formats on real MAGI-2 weights (stored rotated basis), error vs the INT8 weights.
// FP4 = E2M1: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} + sign. NVFP4: blocks of 16, per-block scale (FP8 in the real format);
// MXFP4: blocks of 32, power-of-two scale. Also the uniform INT4 grid and an optimal (Lloyd-Max) 16-level table for comparison.
#include <cstdio>
#include <string>
#include "mref/gemm.hpp"
#include "mref/kitchen_formats.hpp"
#include "mref/safetensors.hpp"
using namespace mref;
static const float FP4[15] = {-6, -4, -3, -2, -1.5f, -1, -0.5f, 0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
static float nearest_fp4(float u) { int b = 0; for (int i = 1; i < 15; ++i) if (std::fabs(FP4[i] - u) < std::fabs(FP4[b] - u)) b = i; return FP4[b]; }
static void fp4(const float* w, long N, long K, int g, int mode, float* out) {  // mode 0: scale absmax/6, 1: power-of-two scale (MX), 2: MSE-refined scale
#pragma omp parallel for schedule(static)
  for (long n = 0; n < N; ++n) for (long k0 = 0; k0 < K; k0 += g) { const float* x = w + n * K + k0; float am = 0; for (int i = 0; i < g; ++i) am = std::max(am, std::fabs(x[i]));
    float s = std::max(am / 6.0f, 1e-30f); if (mode == 1) s = std::exp2(std::ceil(std::log2(s)));
    if (mode == 2) for (int it = 0; it < 3; ++it) { double wc = 0, cc = 0; for (int i = 0; i < g; ++i) { float c = nearest_fp4(x[i] / s); wc += (double)x[i] * c; cc += (double)c * c; } if (cc > 0 && wc > 0) s = (float)(wc / cc); }
    for (int i = 0; i < g; ++i) out[n * K + k0 + i] = nearest_fp4(x[i] / s) * s; } }
int main(int argc, char** argv) {
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); struct T { std::vector<float> w; long N, K; }; std::vector<T> ts;
  for (int L : {2, 20, 37}) for (const char* b : {"gate_proj", "up_proj", "down_proj"}) for (long e : {1L, 1500L, 2900L}) { std::string base = "block.layers." + std::to_string(L) + ".mlp.moe_mlp." + b; auto& w = ck.get(base + ".weight"); auto& s = ck.get(base + ".weight_scale");
    T t; t.N = w.shape[1]; t.K = w.shape[2]; t.w.resize(t.N * t.K); dequantize_int8_rows((const int8_t*)w.data + e * t.N * t.K, (const float*)s.data + e * t.N, t.N, t.K, t.w.data()); ts.push_back(std::move(t)); }
  for (auto nm : {"block.layers.20.attention.linear_qkv", "block.layers.20.mlp.shared_expert_fc1"}) { auto& w = ck.get(std::string(nm) + ".weight"); auto& s = ck.get(std::string(nm) + ".weight_scale"); T t; t.N = 512; t.K = w.shape[1]; t.w.resize(t.N * t.K); dequantize_int8_rows((const int8_t*)w.data, (const float*)s.data, t.N, t.K, t.w.data()); ts.push_back(std::move(t)); }
  auto run = [&](const char* name, double bpw, auto fn) { double e = 0; for (auto& t : ts) { std::vector<float> o(t.w.size()); fn(t, o.data()); e += compare(o.data(), t.w.data(), (long)t.w.size()).rel; } printf("%-58s %5.2f bpw   weight error %5.2f%%\n", name, bpw, 100 * e / ts.size()); };
  run("NVFP4-style: E2M1, blocks of 16, scale = absmax/6", 4.5, [](T& t, float* o) { fp4(t.w.data(), t.N, t.K, 16, 0, o); });
  run("NVFP4-style, MSE-refined block scale", 4.5, [](T& t, float* o) { fp4(t.w.data(), t.N, t.K, 16, 2, o); });
  run("MXFP4-style: E2M1, blocks of 32, power-of-two scale", 4.25, [](T& t, float* o) { fp4(t.w.data(), t.N, t.K, 32, 1, o); });
  run("INT4 uniform, blocks of 16, absmax (for comparison)", 4.5, [](T& t, float* o) { fakequant_groups(t.w.data(), t.N, t.K, 16, 4, false, o); });
  run("16-level optimal table (comfy-kitchen W4A8), blocks of 16", 4.5, [](T& t, float* o) { kitchen_wxa8(t.w.data(), t.N, t.K, 16, 4, o); });
  return 0; }
