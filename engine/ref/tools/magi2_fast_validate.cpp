// Validate the fast CPU forward against the oracle dump and the double-precision reference (incl. routing decisions),
// then time one forward at a realistic size. usage: magi2_fast_validate <ckpt_dir> <oracle_dump> [text_cond.safetensors]
#include <chrono>
#include <cstdio>
#include <random>
#include "mref/magi2_fast.hpp"
using namespace mref; using namespace mref::magi2;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
static double secs(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
int main(int argc, char** argv) {
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); SafetensorsFile D(argv[2]);
  auto t0 = std::chrono::steady_clock::now(); FastModel M(ck); printf("fast model loaded + packed in %.1fs\n", secs(t0)); fflush(stdout);
  auto& vt = D.tensors.at("in.video"); auto& at = D.tensors.at("in.audio"); auto& ct = D.tensors.at("in.context");
  Layout lay{vt.shape[2], vt.shape[3], vt.shape[4], at.shape[2], ct.shape[1]}; const long N = lay.tokens(); Groups g = lay.groups();
  auto video = get(D, "in.video"), audio = get(D, "in.audio"), ctx = get(D, "in.context"); float ts = get(D, "in.timestep")[0];
  std::vector<int> rf(40 * N * MOE_HEADS * TOPK, -1), rr(rf); std::vector<float> v, a; std::vector<std::vector<float>> lo;
  g_route = &rf; t0 = std::chrono::steady_clock::now(); M.forward(lay, video.data(), audio.data(), ctx.data(), ts, v, a, &lo); g_route = nullptr; double tf = secs(t0);
  for (int L : {0, 2, 19, 39}) { char nm[32]; snprintf(nm, sizeof nm, "layer%02d.out", L); auto e = compare(lo[L].data(), get(D, nm).data(), N * WIDTH); printf("fast vs oracle after layer %2d: rel %.3e\n", L, e.rel); }
  printf("fast vs oracle END-TO-END: video rel %.3e  audio rel %.3e   (fast forward %.2fs)\n", compare(v.data(), get(D, "out.video").data(), (long)v.size()).rel, compare(a.data(), get(D, "out.audio").data(), (long)a.size()).rel, tf);
  if (getenv("SKIP_REF") == nullptr) { Rope R = make_rope(lay, M.A.bands); auto x = pre_adapter(M.A, lay, video.data(), audio.data(), ctx.data(), ts); g_route = &rr; for (int L = 0; L < 40; ++L) layer_forward(M.lw[L], x, N, g, R); g_route = nullptr;
    long diff = 0; for (size_t i = 0; i < rf.size(); ++i) diff += rf[i] != rr[i]; std::vector<float> rv, ra; post_adapter(M.A, lay, x, rv, ra);
    printf("fast vs double reference: video rel %.3e audio rel %.3e; routing slots differing: %ld of %zu\n", compare(v.data(), rv.data(), (long)v.size()).rel, compare(a.data(), ra.data(), (long)a.size()).rel, diff, rf.size()); }
  if (argc > 3) {  // realistic size: 256x144, 10 s, real text embedding
    SafetensorsFile T(argv[3]); auto cond = get(T, "cond"); Layout big{32, 9, 16, 250, T.tensors.at("cond").shape[1]};
    std::mt19937 rg(1); std::normal_distribution<float> nd(0, 1); std::vector<float> bv(48 * big.T * big.Hh * big.Ww), ba(64 * big.La); for (auto& x : bv) x = nd(rg); for (auto& x : ba) x = nd(rg);
    for (auto& t : g_tm) t = 0; t0 = std::chrono::steady_clock::now(); M.forward(big, bv.data(), ba.data(), cond.data(), 999.0f, v, a); double tb = secs(t0);
    double fl = 2.0 * big.tokens() * (36 * 151e6 + 4 * 113e6) + 4.0 * big.tokens() * big.tokens() * 3072 * 40;
    printf("realistic forward: %ld tokens (video %ld, audio %ld, text %ld): %.1fs  (~%.0f TFLOP -> %.0f GFLOPS effective); video rms %.3f audio rms %.3f\n",
           big.tokens(), big.T * big.Hh * big.Ww, big.La, big.Lt, tb, fl / 1e12, fl / tb / 1e9, std::sqrt(compare(v.data(), v.data(), 1).cos * 0 + [&] { double s = 0; for (float x : v) s += x * x; return s / v.size(); }()), std::sqrt([&] { double s = 0; for (float x : a) s += x * x; return s / a.size(); }())); }
  const char* nm[8] = {"mhc+connect", "attn linears", "attn core", "dense mlp (L0,1,38,39)", "moe dense linears", "moe routing", "moe experts", "misc"};
  if (argc > 3) for (int i = 0; i < 8; ++i) printf("  %-24s %7.1fs\n", nm[i], g_tm[i]);
  return 0; }
