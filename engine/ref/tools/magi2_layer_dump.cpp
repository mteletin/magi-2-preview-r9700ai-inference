// Dump every stage of chosen layers for one real forward (cond pass) so the GPU kernels can be validated stage by stage.
// usage: magi2_layer_dump <ckpt_dir> <cond.st> <run.st with noise.video/noise.audio or traj.x_t> <out_dir> <sigma> <layers,comma> [W H seconds] [traj_step]
#include <cstdio>
#include "mref/magi2_fast.hpp"
using namespace mref; using namespace mref::magi2;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
int main(int argc, char** argv) {
  if (argc < 7) return 2; Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); SafetensorsFile C(argv[2]), Rn(argv[3]); const std::string out = argv[4]; const float sigma = atof(argv[5]);
  std::vector<int> layers; for (const char* p = argv[6]; *p;) { layers.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
  const long Wd = argc > 7 ? atol(argv[7]) : 256, Ht = argc > 8 ? atol(argv[8]) : 144; const double secs = argc > 9 ? atof(argv[9]) : 10.0; const int tstep = argc > 10 ? atoi(argv[10]) : -1;
  const long T = (long)((std::lround(secs * 25.0) - 1) / 8 + 1), La = std::lround(secs * 25.0); auto cond = get(C, "cond"); Layout lay{T, Ht / 16, Wd / 16, La, C.tensors.at("cond").shape[1]}; const long Nv = T * lay.Hh * lay.Ww, nvid = 48 * Nv, naud = 64 * La;
  std::vector<float> video, audio;
  if (tstep >= 0) { auto xt = get(Rn, "traj.x_t"); const long per = nvid + naud; video.assign(xt.begin() + tstep * per, xt.begin() + tstep * per + nvid); audio.assign(xt.begin() + tstep * per + nvid, xt.begin() + (tstep + 1) * per); }
  else { video = get(Rn, "noise.video"); audio = get(Rn, "noise.audio"); }
  // env MAGI2_ACT_BITS=16|8: bf16 rounding / per-row INT8 of every linear and expert input (noise-floor references, C032)
  if (getenv("MAGI2_ACT_BITS")) g_act_bits = atoi(getenv("MAGI2_ACT_BITS"));
  // env MAGI2_REFS=<file with ref_latent_k / ref_token_k>: reference images in the layout
  Refs refs; std::unique_ptr<SafetensorsFile> rf; if (getenv("MAGI2_REFS")) { rf.reset(new SafetensorsFile(getenv("MAGI2_REFS"))); refs = load_refs(*rf, lay); }
  FastModel M(ck); const long N = lay.tokens(); Groups g = lay.groups(); Rope R = make_rope(lay, M.A.bands); printf("tokens %ld (video %ld audio %ld text %ld), sigma %.5f\n", N, g.n[0], g.n[1], g.n[2], sigma); fflush(stdout);
  auto x = M.pre(lay, video.data(), audio.data(), cond.data(), sigma * 1000.0f, &refs);
  // env MAGI2_DUMP_STATES=<file>: raw fp32 stream state [41][N][12288] (after the pre-adapter, then after every layer) for the GPU forward test
  FILE* fs = getenv("MAGI2_DUMP_STATES") ? fopen(getenv("MAGI2_DUMP_STATES"), "wb") : nullptr; if (fs) fwrite(x.data(), 4, x.size(), fs);
  for (int L = 0; L < 40; ++L) { const bool want = std::find(layers.begin(), layers.end(), L) != layers.end(); StOut st;
    if (want) { g_ld = &st; g_ld_layer = L; }
    fast_layer_forward(M.fl[L], x, N, g, R);
    if (fs) { fwrite(x.data(), 4, x.size(), fs); fflush(fs); }
    if (want) { g_ld = nullptr; g_ld_layer = -1; st.add("rope_cos", {N, 48}, R.cs); st.add("rope_sin", {N, 48}, R.sn); st.meta = {{"layer", std::to_string(L)}, {"n_video", std::to_string(g.n[0])}, {"n_audio", std::to_string(g.n[1])}, {"n_text", std::to_string(g.n[2])}, {"sigma", argv[5]}};
      char fn[512]; snprintf(fn, sizeof fn, "%s/L%02d.safetensors", out.c_str(), L); st.save(fn); printf("layer %d dumped: %zu tensors -> %s\n", L, st.t.size(), fn); fflush(stdout); } }
  if (fs) fclose(fs);
  std::vector<float> vo, ao; M.post(lay, x, vo, ao); StOut fin; fin.add("x_final", {N, WIDTH}, x); fin.add("out.video", {48, Nv}, vo); fin.add("out.audio", {64, La}, ao); fin.add("in.video", {48, Nv}, video); fin.add("in.audio", {64, La}, audio); fin.save(out + "/final.safetensors");
  return 0; }
