// CPU experiment: weight-only low-bit quantisers on REAL MAGI-2 weights (stored rotated basis, INT8-dequantised reference).
// Methods: RTN (absmax), MSE-optimal clipping (sym/asym), learned non-uniform codebook with refined per-group scale.
// Codebooks are trained on ONE expert (layer 20 gate expert 11) and evaluated on others.
// Metric: relative weight error (== output error for random activations, see C017) vs effective bits per weight.
// usage: quantizer_lab <ckpt_dir>
#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include "mref/gemm.hpp"
#include "mref/safetensors.hpp"
using namespace mref;
using Quantizer = std::function<void(const float*, long, float*)>;  // one group in, reconstructed group out

static void rtn_sym(const float* w, long n, int bits, float* o) { int qm = (1 << (bits - 1)) - 1; float am = 0; for (long i = 0; i < n; ++i) am = std::max(am, std::fabs(w[i]));
  float s = std::max(am / qm, 1e-30f); for (long i = 0; i < n; ++i) o[i] = std::min<float>(qm, std::max<float>(-qm - 1, std::nearbyintf(w[i] / s))) * s; }
static double mse_sym(const float* w, long n, float s, int bits, float* o) { int qm = (1 << (bits - 1)) - 1; double e = 0;
  for (long i = 0; i < n; ++i) { o[i] = std::min<float>(qm, std::max<float>(-qm - 1, std::nearbyintf(w[i] / s))) * s; double d = o[i] - w[i]; e += d * d; } return e; }
static void clip_sym(const float* w, long n, int bits, float* o) { int qm = (1 << (bits - 1)) - 1; float am = 0; for (long i = 0; i < n; ++i) am = std::max(am, std::fabs(w[i]));
  double best = 1e300; float bs = am / qm; std::vector<float> tmp(n);
  for (int a = 40; a <= 100; a += 2) { float s = std::max(am * a / 100.f / qm, 1e-30f); double e = mse_sym(w, n, s, bits, tmp.data()); if (e < best) { best = e; bs = s; } }
  mse_sym(w, n, bs, bits, o); }
static double mse_asym(const float* w, long n, float lo, float hi, int bits, float* o) { int qm = (1 << bits) - 1; float s = std::max((hi - lo) / qm, 1e-30f); float z = std::nearbyintf(-lo / s); double e = 0;
  for (long i = 0; i < n; ++i) { float q = std::min<float>(qm, std::max(0.f, std::nearbyintf(w[i] / s) + z)); o[i] = (q - z) * s; double d = o[i] - w[i]; e += d * d; } return e; }
static void rtn_asym(const float* w, long n, int bits, float* o) { float mn = w[0], mx = w[0]; for (long i = 0; i < n; ++i) { mn = std::min(mn, w[i]); mx = std::max(mx, w[i]); } mse_asym(w, n, mn, mx, bits, o); }
static void clip_asym(const float* w, long n, int bits, float* o) { float mn = w[0], mx = w[0]; for (long i = 0; i < n; ++i) { mn = std::min(mn, w[i]); mx = std::max(mx, w[i]); }
  float mid = 0.5f * (mn + mx); double best = 1e300; float bl = mn, bh = mx; std::vector<float> tmp(n);
  for (int a = 50; a <= 100; a += 2) { float lo = mid - (mid - mn) * a / 100.f, hi = mid + (mx - mid) * a / 100.f; double e = mse_asym(w, n, lo, hi, bits, tmp.data()); if (e < best) { best = e; bl = lo; bh = hi; } }
  mse_asym(w, n, bl, bh, bits, o); }

// Learned codebook (levels in units of the group's refined scale). Quantise: nearest level, then refine scale s=(w.c)/(c.c), 3 rounds.
struct Codebook { std::vector<float> lv; };
static int nearest(const std::vector<float>& lv, float u) { int lo = 0, hi = (int)lv.size() - 1; while (hi - lo > 1) { int m = (lo + hi) / 2; if (lv[m] <= u) lo = m; else hi = m; } return std::fabs(lv[lo] - u) <= std::fabs(lv[hi] - u) ? lo : hi; }
static void cb_quant(const float* w, long n, const Codebook& cb, float* o) {
  double ss = 0; for (long i = 0; i < n; ++i) ss += (double)w[i] * w[i]; float s = std::max<float>(std::sqrt(ss / n), 1e-30f); std::vector<int> idx(n);
  for (int it = 0; it < 4; ++it) { double wc = 0, cc = 0; for (long i = 0; i < n; ++i) { idx[i] = nearest(cb.lv, w[i] / s); float c = cb.lv[idx[i]]; wc += (double)w[i] * c; cc += (double)c * c; } if (cc > 0 && wc > 0) s = (float)(wc / cc); }
  for (long i = 0; i < n; ++i) o[i] = cb.lv[nearest(cb.lv, w[i] / s)] * s; }
// Train: Lloyd-Max on normalised samples, jointly with the same refined-scale procedure (alternating).
static Codebook train_cb(const std::vector<float>& W, long rows, long K, int g, int bits) {
  int L = 1 << bits; Codebook cb; cb.lv.resize(L); for (int i = 0; i < L; ++i) cb.lv[i] = (i + 0.5f) / L * 4.0f - 2.0f;  // init in [-2,2]
  // normalise each group by its rms, gather
  std::vector<float> u; u.reserve(W.size()); for (long r = 0; r < rows; ++r) for (long k0 = 0; k0 < K; k0 += g) { double ss = 0; for (long k = k0; k < k0 + g; ++k) ss += (double)W[r*K+k]*W[r*K+k]; float s = std::sqrt(ss / g) + 1e-30f; for (long k = k0; k < k0 + g; ++k) u.push_back(W[r*K+k] / s); }
  for (int it = 0; it < 60; ++it) { std::vector<double> sum(L, 0), cnt(L, 0); for (float x : u) { int j = nearest(cb.lv, x); sum[j] += x; cnt[j] += 1; }
    for (int j = 0; j < L; ++j) if (cnt[j] > 0) cb.lv[j] = (float)(sum[j] / cnt[j]); std::sort(cb.lv.begin(), cb.lv.end()); }
  return cb; }

struct Row { std::string name; double bpw; Quantizer q; };
static double eval(const Quantizer& q, const std::vector<float>& W, long rows, long K, int g) { std::vector<float> o(W.size());
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; ++r) for (long k0 = 0; k0 < K; k0 += g) q(&W[r*K+k0], g, &o[r*K+k0]);
  return compare(o.data(), W.data(), (long)W.size()).rel; }

int main(int argc, char** argv) {
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json");
  struct T { std::vector<float> w; long rows, K; std::string tag; }; std::vector<T> eval_set, train;
  auto load_expert = [&](int L, const char* bank, long e, bool dst_train) { std::string b = "block.layers." + std::to_string(L) + ".mlp.moe_mlp." + bank; auto& w = ck.get(b + ".weight"); auto& s = ck.get(b + ".weight_scale");
    long N = w.shape[1], K = w.shape[2]; T t; t.rows = N; t.K = K; t.w.resize(N * K); t.tag = std::string("expert ") + bank; dequantize_int8_rows((const int8_t*)w.data + e * N * K, (const float*)s.data + e * N, N, K, t.w.data()); (dst_train ? train : eval_set).push_back(std::move(t)); };
  auto load_dense = [&](int L, const char* nm, const char* tag) { std::string b = "block.layers." + std::to_string(L) + "." + nm; auto& w = ck.get(b + ".weight"); auto& s = ck.get(b + ".weight_scale");
    long N = std::min<long>(w.shape[0], 512), K = w.shape[1]; T t; t.rows = N; t.K = K; t.w.resize(N * K); t.tag = tag; dequantize_int8_rows((const int8_t*)w.data, (const float*)s.data, N, K, t.w.data()); eval_set.push_back(std::move(t)); };
  load_expert(20, "gate_proj", 11, true);  // training expert
  for (int L : {2, 20, 37}) for (const char* b : {"gate_proj", "up_proj", "down_proj"}) for (long e : {1L, 700L, 2900L}) load_expert(L, b, e, false);
  load_dense(20, "attention.linear_qkv", "dense qkv"); load_dense(20, "mlp.shared_expert_fc1", "dense shared"); load_dense(2, "attention.linear_proj", "dense proj");
  printf("eval tensors: %zu (training: 1 expert, not in eval)\n", eval_set.size());
  printf("%-34s %6s | %8s %8s | %8s\n", "method", "bpw", "experts%", "dense%", "all%");
  struct Cell { double e = 0, d = 0; int ne = 0, nd = 0; };
  auto run = [&](const std::string& name, double bpw, const Quantizer& q, int g) { double e = 0, d = 0; int ne = 0, nd = 0;
    for (auto& t : eval_set) { double r = eval(q, t.w, t.rows, t.K, g); if (t.tag.rfind("expert", 0) == 0) { e += r; ++ne; } else { d += r; ++nd; } }
    printf("%-34s %6.3f | %8.3f %8.3f | %8.3f\n", name.c_str(), bpw, 100 * e / ne, 100 * d / nd, 100 * (e + d) / (ne + nd)); fflush(stdout); };
  for (int g : {16, 32, 64, 128}) { char n[64];
    for (int bits : {4}) {
      snprintf(n, sizeof n, "w%d RTN sym g%d", bits, g);        run(n, bits + 16.0 / g, [=](const float* w, long k, float* o) { rtn_sym(w, k, bits, o); }, g);
      snprintf(n, sizeof n, "w%d RTN asym g%d", bits, g);       run(n, bits + (16.0 + bits) / g, [=](const float* w, long k, float* o) { rtn_asym(w, k, bits, o); }, g);
      snprintf(n, sizeof n, "w%d clip sym g%d", bits, g);       run(n, bits + 16.0 / g, [=](const float* w, long k, float* o) { clip_sym(w, k, bits, o); }, g);
      snprintf(n, sizeof n, "w%d clip asym g%d", bits, g);      run(n, bits + (16.0 + bits) / g, [=](const float* w, long k, float* o) { clip_asym(w, k, bits, o); }, g);
      Codebook cb = train_cb(train[0].w, train[0].rows, train[0].K, g, bits);
      snprintf(n, sizeof n, "w%d codebook(learned) g%d", bits, g); run(n, bits + 16.0 / g, [=](const float* w, long k, float* o) { cb_quant(w, k, cb, o); }, g);
      if (g == 32 && bits == 4) { printf("   learned 4-bit levels (g32, units of refined scale): "); for (float v : cb.lv) printf("%.3f ", v); printf("\n"); } } }
  for (int bits : {3, 5, 6}) for (int g : {32, 64}) { char n[64]; Codebook cb = train_cb(train[0].w, train[0].rows, train[0].K, g, bits);
    snprintf(n, sizeof n, "w%d RTN sym g%d", bits, g);        run(n, bits + 16.0 / g, [=](const float* w, long k, float* o) { rtn_sym(w, k, bits, o); }, g);
    snprintf(n, sizeof n, "w%d codebook(learned) g%d", bits, g); run(n, bits + 16.0 / g, [=](const float* w, long k, float* o) { cb_quant(w, k, cb, o); }, g); }
  return 0; }
