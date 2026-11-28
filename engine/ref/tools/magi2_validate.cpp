// Validate the C++ MAGI-2 reference against the fork oracle dump (oracle/out/*.safetensors).
// usage: magi2_validate <ckpt_dir> <oracle_dump.safetensors> [layers_to_check|all]
#include <chrono>
#include <cstdio>
#include "mref/magi2.hpp"
#include "mref/quant.hpp"
using namespace mref; using namespace mref::magi2;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
static void report(const char* what, const std::vector<float>& a, const std::vector<float>& ref) { auto e = compare(a.data(), ref.data(), (long)ref.size()); printf("%-34s rel %.3e  maxabs %.3e  cos %.9f\n", what, e.rel, e.maxabs, e.cos); fflush(stdout); }
int main(int argc, char** argv) {
  if (argc < 3) return 2; Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); Weights W(ck); SafetensorsFile D(argv[2]);
  auto& vt = D.tensors.at("in.video"); auto& at = D.tensors.at("in.audio"); auto& ct = D.tensors.at("in.context");
  Layout lay{vt.shape[2], vt.shape[3], vt.shape[4], at.shape[2], ct.shape[1]}; Refs refs = load_refs(D, lay, "in."); const long N = lay.tokens(); Groups g = lay.groups();
  printf("layout T=%ld H=%ld W=%ld audio=%ld text=%ld references=%zu -> %ld tokens\n", lay.T, lay.Hh, lay.Ww, lay.La, lay.Lt, lay.refs.size(), N);
  auto video = get(D, "in.video"), audio = get(D, "in.audio"), ctx = get(D, "in.context"); float ts = get(D, "in.timestep")[0];
  Adapters A = load_adapters(W); Rope R = make_rope(lay, A.bands);
  auto h0 = pre_adapter(A, lay, video.data(), audio.data(), ctx.data(), ts, &refs); report("pre_adapter vs layer00.in", h0, get(D, "layer00.in"));
  // teacher-forced per layer
  auto t0 = std::chrono::steady_clock::now();
  for (int L = 0; L < 40; ++L) { char nm[64]; snprintf(nm, sizeof nm, "layer%02d", L);
    LayerW lw = load_layer(W, L); auto x = get(D, std::string(nm) + ".in"); layer_forward(lw, x, N, g, R);
    char lab[64]; snprintf(lab, sizeof lab, "layer %2d teacher-forced (%s)", L, lw.mm ? "dense" : "moe"); report(lab, x, get(D, std::string(nm) + ".out")); }
  printf("teacher-forced pass: %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  { std::vector<float> v, a; post_adapter(A, lay, get(D, "layer39.out"), v, a); report("post_adapter video (teacher-forced)", v, get(D, "out.video")); report("post_adapter audio (teacher-forced)", a, get(D, "out.audio")); }
  // free-running end to end
  t0 = std::chrono::steady_clock::now(); auto x = h0;
  for (int L = 0; L < 40; ++L) { LayerW lw = load_layer(W, L); layer_forward(lw, x, N, g, R); if (L % 10 == 9 || L == 0) { char nm[64]; snprintf(nm, sizeof nm, "layer%02d.out", L); char lab[64]; snprintf(lab, sizeof lab, "free-running after layer %2d", L); report(lab, x, get(D, nm)); } }
  std::vector<float> v, a; post_adapter(A, lay, x, v, a); report("END-TO-END out.video", v, get(D, "out.video")); report("END-TO-END out.audio", a, get(D, "out.audio"));
  printf("free-running forward: %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0; }
