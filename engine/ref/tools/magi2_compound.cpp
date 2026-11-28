// EC0 (CPU, tiny oracle input): how do perturbations and W8A8 activation quantisation grow through the 40 layers?
// usage: magi2_compound <ckpt_dir> <oracle_dump.safetensors>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <set>
#include "mref/magi2.hpp"
using namespace mref; using namespace mref::magi2;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
struct Run { std::vector<std::vector<float>> layer; std::vector<int> route; std::vector<float> v, a; };
int main(int argc, char** argv) {
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); Weights W(ck); SafetensorsFile D(argv[2]);
  auto& vt = D.tensors.at("in.video"); auto& at = D.tensors.at("in.audio"); auto& ct = D.tensors.at("in.context");
  Layout lay{vt.shape[2], vt.shape[3], vt.shape[4], at.shape[2], ct.shape[1]}; const long N = lay.tokens(); Groups g = lay.groups();
  auto video = get(D, "in.video"), audio = get(D, "in.audio"), ctx = get(D, "in.context"); float ts = get(D, "in.timestep")[0];
  Adapters A = load_adapters(W); Rope R = make_rope(lay, A.bands); auto h0 = pre_adapter(A, lay, video.data(), audio.data(), ctx.data(), ts);
  std::vector<LayerW> layers; for (int L = 0; L < 40; ++L) layers.push_back(load_layer(W, L));
  auto run = [&](std::vector<float> x, int act_all, int act_only_layer) { Run r; r.route.assign(40 * N * MOE_HEADS * TOPK, -1); g_route = &r.route;
    for (int L = 0; L < 40; ++L) { g_act_bits = (act_all || L == act_only_layer) ? 8 : 0; layer_forward(layers[L], x, N, g, R); r.layer.push_back(x); }
    g_act_bits = 0; g_route = nullptr; post_adapter(A, lay, x, r.v, r.a); return r; };
  auto t0 = std::chrono::steady_clock::now(); Run base = run(h0, 0, -1);
  printf("baseline forward %.1fs (float activations, INT8 weights; = oracle semantics)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  auto flips = [&](const Run& r, int L) { long c = 0; for (long n = 0; n < N; ++n) for (int h = 0; h < MOE_HEADS; ++h) { std::set<int> a, b; for (int t = 0; t < TOPK; ++t) { long i = ((L * N + n) * MOE_HEADS + h) * TOPK + t; a.insert(base.route[i]); b.insert(r.route[i]); }
      for (int e : a) if (!b.count(e)) ++c; } return c; };
  auto show = [&](const char* name, const Run& r) {
    printf("\n== %s\n layer:", name); for (int L : {0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 37, 38, 39}) printf(" %8d", L); printf("\n rel  :");
    for (int L : {0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 37, 38, 39}) printf(" %8.2e", compare(r.layer[L].data(), base.layer[L].data(), N * WIDTH).rel); printf("\n flips:");
    for (int L : {0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 37, 38, 39}) printf(" %8ld", (L >= 2 && L <= 37) ? flips(r, L) : 0L);
    long tot = 0; for (int L = 2; L <= 37; ++L) tot += flips(r, L);
    const long Nv = lay.T * lay.Hh * lay.Ww; double da = 0, na = 0; for (long n = Nv; n < Nv + lay.La; ++n) for (long c = 0; c < WIDTH; ++c) { double d = r.layer[39][n * WIDTH + c] - base.layer[39][n * WIDTH + c]; da += d * d; na += (double)base.layer[39][n * WIDTH + c] * base.layer[39][n * WIDTH + c]; }
    long fa = 0; for (int L = 2; L <= 37; ++L) for (long n = Nv; n < Nv + lay.La; ++n) for (int h = 0; h < MOE_HEADS; ++h) { std::set<int> a, b; for (int t = 0; t < TOPK; ++t) { long i = ((L * N + n) * MOE_HEADS + h) * TOPK + t; a.insert(base.route[i]); b.insert(r.route[i]); } for (int e : a) if (!b.count(e)) ++fa; }
    printf("\n audio tokens: stream rel err after layer 39 %.3e, routing changes %.3f%%", std::sqrt(da / na), 100.0 * fa / (36 * lay.La * MOE_HEADS * TOPK));
    printf("\n routing changes total: %ld of %ld selections (%.3f%%)\n OUTPUT rel err: video %.3e  audio %.3e\n", tot, 36 * N * MOE_HEADS * TOPK, 100.0 * tot / (36 * N * MOE_HEADS * TOPK),
           compare(r.v.data(), base.v.data(), (long)base.v.size()).rel, compare(r.a.data(), base.a.data(), (long)base.a.size()).rel); fflush(stdout); };
  std::mt19937 rg(7); std::normal_distribution<float> nd(0, 1);
  for (double eps : {1e-4}) { auto x = h0; double nrm = 0; for (float v : h0) nrm += (double)v * v; nrm = std::sqrt(nrm / h0.size());
    for (auto& v : x) v += (float)(eps * nrm * nd(rg)); char nm[96]; snprintf(nm, sizeof nm, "input perturbation, relative %.0e (gain of the network itself)", eps); show(nm, run(x, 0, -1)); }
  { std::vector<float> mg(40 * N * MOE_HEADS, 0.f); g_margin = &mg; run(h0, 0, -1); g_margin = nullptr; std::vector<float> m; for (int L = 2; L <= 37; ++L) for (long i = 0; i < N * MOE_HEADS; ++i) m.push_back(mg[L * N * MOE_HEADS + i]);
    std::sort(m.begin(), m.end()); auto q = [&](double f) { return m[(size_t)(f * (m.size() - 1))]; };
    printf("\n== routing margin key(6th)-key(7th), %zu decisions: p1 %.2e  p10 %.2e  median %.2e  p90 %.2e ; fraction < 1e-3: %.2f%%, < 1e-4: %.2f%%\n", m.size(), q(0.01), q(0.1), q(0.5), q(0.9),
      100.0 * (std::lower_bound(m.begin(), m.end(), 1e-3f) - m.begin()) / m.size(), 100.0 * (std::lower_bound(m.begin(), m.end(), 1e-4f) - m.begin()) / m.size()); }
  g_act_bits = 0; { Run r; auto x = h0; r.route.assign(40 * N * MOE_HEADS * TOPK, -1); g_route = &r.route; for (int L = 0; L < 40; ++L) { g_act_bits = 16; layer_forward(layers[L], x, N, g, R); r.layer.push_back(x); } g_act_bits = 0; g_route = nullptr; post_adapter(A, lay, x, r.v, r.a);
    show("BF16 activations into every linear + expert (official-reference-like numerics = intrinsic noise floor)", r); }
  show("W8A8: INT8 activations in every linear + expert (all layers)", run(h0, 1, -1));
  { const long Nv = lay.T * lay.Hh * lay.Ww; g_prot_lo = Nv; g_prot_hi = Nv + lay.La; show("W8A8 on video+text tokens, AUDIO tokens kept fp32 (audio precision lane)", run(h0, 1, -1));
    g_prot_hi = N; show("W8A8 on video tokens only, AUDIO+TEXT tokens fp32", run(h0, 1, -1));
    g_prot_lo = 0; g_prot_hi = Nv; show("W8A8 on audio+text tokens only, VIDEO fp32 (control)", run(h0, 1, -1)); g_prot_lo = g_prot_hi = -1; }
  return 0; }
