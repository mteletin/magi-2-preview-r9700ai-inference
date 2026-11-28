// MAGI-2 text-to-audio+video sampling on CPU with the fast forward: flow-UniPC (bh2, order 2, as the fork's
// sample_uni_pc_flow), flow_unipc schedule (shift 7), dual CFG (video s_v, audio s_a) on the two forwards per step.
// usage: magi2_sample <ckpt_dir> <cond.st> <neg.st> <out.st> <W> <H> <seconds> <steps> <seed> <mode> [s_video=5] [s_audio=7]
//   mode: fp32 | bf16 | w8a8 | w8a8_lane_audio | w8a8_lane_audiotext
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include "mref/magi2_fast.hpp"
#include "mref/st_write.hpp"
using namespace mref; using namespace mref::magi2;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
static double lam(double s) { return std::log(1 - s) - std::log(s); }
struct Coef { double h_phi_1, b_h; std::vector<double> rks, b; };
static Coef coef(const std::vector<double>& sch, int step, double st, double s0, int order, int hoff) {
  Coef c; const double l0 = lam(s0), h = lam(st) - l0; for (int k = 1; k < order; ++k) c.rks.push_back((lam(sch[step - k - hoff]) - l0) / h); c.rks.push_back(1.0);
  const double hh = -h; c.h_phi_1 = std::expm1(hh); double hpk = c.h_phi_1 / hh - 1; c.b_h = std::expm1(hh); double fact = 1;
  for (int k = 1; k <= order; ++k) { c.b.push_back(hpk * fact / c.b_h); fact *= k + 1; hpk = hpk / hh - 1 / fact; } return c; }
int main(int argc, char** argv) {
  if (argc < 11) { fprintf(stderr, "see header\n"); return 2; }
  const std::string mode = argv[10]; const long Wd = atol(argv[5]), Ht = atol(argv[6]); const double secs = atof(argv[7]); const int steps = atoi(argv[8]); const uint64_t seed = strtoull(argv[9], 0, 10);
  const float s_v = argc > 11 ? atof(argv[11]) : 5.0f, s_a = argc > 12 ? atof(argv[12]) : 7.0f;
  if (getenv("MAGI2_TOY")) {  // sampler-math check: x0 = linspace(-1, 1, 64); denoised = 0.3 x + 0.7 (1 - sigma); no model
    const int n = 64; std::vector<double> sch(steps + 1); { const double st0 = (double)(float)0.999, dlt = (0.0 - st0) / steps; for (int i = 0; i < steps; ++i) { double q = st0 + i * dlt; sch[i] = (double)(float)(7.0 * q / (1 + 6.0 * q)); } sch[steps] = 0.0; }
    std::vector<float> x(n); for (int i = 0; i < n; ++i) x[i] = -1.0f + 2.0f * i / (n - 1);
    std::vector<std::vector<float>> outs; std::vector<float> last; bool have_last = false; int this_order = 1, lower = 0; const int order = 2;
    for (int i = 0; i < steps; ++i) { std::vector<float> den(n); for (int j = 0; j < n; ++j) den[j] = 0.3f * x[j] + 0.7f * (float)(1.0 - sch[i]);
      if (have_last) { const double st = sch[i], s0 = sch[i - 1]; Coef c = coef(sch, i, st, s0, this_order, 1); std::vector<double> rhos; if (this_order == 1) rhos = {0.5}; else { double r10 = c.rks[0], det = 1 - r10; rhos = {(c.b[0] - c.b[1]) / det, (c.b[1] - r10 * c.b[0]) / det}; }
        const auto& m0 = outs.back(); for (int j = 0; j < n; ++j) { double corr = 0; if (this_order == 2) corr = rhos[0] * ((outs[outs.size() - 2][j] - m0[j]) / c.rks[0]); x[j] = (float)(st / s0 * last[j] - (1 - st) * c.h_phi_1 * m0[j] - (1 - st) * c.b_h * (corr + rhos.back() * (den[j] - m0[j]))); } }
      outs.push_back(den); if ((int)outs.size() > order) outs.erase(outs.begin()); this_order = std::min({order, steps - i, lower + 1}); last = x; have_last = true;
      { const double st = sch[i + 1], s0 = sch[i]; Coef c = coef(sch, i, st, s0, this_order, 0); const auto& m0 = outs.back(); for (int j = 0; j < n; ++j) { double pred = 0; if (this_order == 2) pred = 0.5 * ((outs[0][j] - m0[j]) / c.rks[0]); x[j] = (float)(st / s0 * x[j] - (1 - st) * c.h_phi_1 * m0[j] - (1 - st) * c.b_h * pred); } }
      lower = std::min(lower + 1, order); }
    printf("OURS steps=%d:", steps); for (int j : {0, 1, 31, 62, 63}) printf(" %.7f", x[j]); double cs = 0; for (float v : x) cs += v; printf("  sum %.7f\n", cs); return 0; }
  Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); SafetensorsFile C(argv[2]), Ng(argv[3]); auto cond = get(C, "cond"), neg = get(Ng, "cond");
  const long T = (long)((std::lround(secs * 25.0) - 1) / 8 + 1), La = std::lround(secs * 25.0);
  Layout lc{T, Ht / 16, Wd / 16, La, C.tensors.at("cond").shape[1]}, lu{T, Ht / 16, Wd / 16, La, Ng.tensors.at("cond").shape[1]};
  const long Nv = T * lc.Hh * lc.Ww, nvid = 48 * Nv, naud = 64 * La;
  printf("mode %s  %ldx%ld %.2fs -> latent T=%ld H=%ld W=%ld (%ld video tokens), audio %ld, text cond %ld / neg %ld; steps %d seed %lu cfg v%.1f a%.1f\n", mode.c_str(), Wd, Ht, secs, T, lc.Hh, lc.Ww, Nv, La, lc.Lt, lu.Lt, steps, (unsigned long)seed, s_v, s_a); fflush(stdout);
  auto t0 = std::chrono::steady_clock::now(); FastModel M(ck); printf("model ready %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); fflush(stdout);
  std::mt19937_64 rg(seed); std::normal_distribution<float> nd(0, 1); std::vector<float> x(nvid + naud); for (auto& v : x) v = nd(rg);
  if (getenv("MAGI2_NOISE_EPS")) { const float eps = atof(getenv("MAGI2_NOISE_EPS")); std::mt19937_64 r2(seed + 99991); for (auto& v : x) v += eps * nd(r2); printf("initial noise perturbed by eps=%g\n", eps); }
  const std::vector<float> noise = x;
  // fork flow_unipc_scheduler: numpy.linspace(float32(0.999), 0, steps+1)[:-1] in float64, shifted, cast to float32
  std::vector<double> sch(steps + 1); { const double st0 = (double)(float)0.999, dlt = (0.0 - st0) / steps; for (int i = 0; i < steps; ++i) { double s = st0 + i * dlt; sch[i] = (double)(float)(7.0 * s / (1 + 6.0 * s)); } sch[steps] = 0.0; }
  auto set_mode = [&](const Layout& lay) { g_act_bits = mode == "fp32" ? 0 : mode == "bf16" ? 16 : 8; g_prot_lo = g_prot_hi = -1;
    if (mode == "w8a8_lane_audio") { g_prot_lo = Nv; g_prot_hi = Nv + La; } else if (mode == "w8a8_lane_audiotext") { g_prot_lo = Nv; g_prot_hi = lay.tokens(); } };
  StOut out; std::vector<float> traj_audio, traj_x;
  // optional attention dumps: MAGI2_DUMP_PREFIX=/path/name MAGI2_DUMP_STEPS=0,5,9 MAGI2_DUMP_LAYERS=0,2,10,20,30,37,39 (cond pass only)
  std::vector<int> dump_steps; std::string dump_prefix = getenv("MAGI2_DUMP_PREFIX") ? getenv("MAGI2_DUMP_PREFIX") : "";
  auto parse = [](const char* e) { std::vector<int> v; if (!e) return v; const char* p = e; while (*p) { v.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return v; };
  dump_steps = parse(getenv("MAGI2_DUMP_STEPS")); g_attn_dump_layers = parse(getenv("MAGI2_DUMP_LAYERS")); int cur_step = 0;
  auto denoise = [&](const std::vector<float>& xs, double sigma) {  // -> guided x0 prediction
    std::vector<float> vc, ac, vu, au; const float ts = (float)sigma * 1000.0f;
    if (!dump_prefix.empty() && std::find(dump_steps.begin(), dump_steps.end(), cur_step) != dump_steps.end()) { char b[64]; snprintf(b, sizeof b, "_s%02d", cur_step); g_attn_dump_prefix = dump_prefix + b; }
    set_mode(lc); M.forward(lc, xs.data(), xs.data() + nvid, cond.data(), ts, vc, ac); g_attn_dump_prefix.clear();
    set_mode(lu); M.forward(lu, xs.data(), xs.data() + nvid, neg.data(), ts, vu, au); g_act_bits = 0; g_prot_lo = g_prot_hi = -1;
    std::vector<float> d(nvid + naud);
    for (long i = 0; i < nvid; ++i) { float v = vu[i] + s_v * (vc[i] - vu[i]); d[i] = xs[i] - (float)sigma * v; }
    for (long i = 0; i < naud; ++i) { float v = au[i] + s_a * (ac[i] - au[i]); d[nvid + i] = xs[nvid + i] - (float)sigma * v; }
    return d; };
  std::vector<std::vector<float>> outs; std::vector<float> last; bool have_last = false; int this_order = 1, lower = 0; const int order = 2; const long NX = nvid + naud;
  for (int i = 0; i < steps; ++i) {
    auto ts0 = std::chrono::steady_clock::now(); cur_step = i; auto den = denoise(x, sch[i]);
    traj_audio.insert(traj_audio.end(), den.begin() + nvid, den.end()); traj_x.insert(traj_x.end(), x.begin(), x.end());
    if (have_last) { const double st = sch[i], s0 = sch[i - 1]; Coef c = coef(sch, i, st, s0, this_order, 1);
      std::vector<double> rhos; if (this_order == 1) rhos = {0.5}; else { double r00 = 1, r01 = 1, r10 = c.rks[0], r11 = 1, det = r00 * r11 - r01 * r10; rhos = {(c.b[0] * r11 - r01 * c.b[1]) / det, (r00 * c.b[1] - r10 * c.b[0]) / det}; }
      const auto& m0 = outs.back();
      for (long j = 0; j < NX; ++j) { double corr = 0; if (this_order == 2) corr = rhos[0] * ((outs[outs.size() - 2][j] - m0[j]) / c.rks[0]);
        x[j] = (float)(st / s0 * last[j] - (1 - st) * c.h_phi_1 * m0[j] - (1 - st) * c.b_h * (corr + rhos.back() * (den[j] - m0[j]))); } }
    outs.push_back(den); if ((int)outs.size() > order) outs.erase(outs.begin());
    this_order = std::min({order, steps - i, lower + 1}); last = x; have_last = true;
    { const double st = sch[i + 1], s0 = sch[i]; Coef c = coef(sch, i, st, s0, this_order, 0); const auto& m0 = outs.back();
      for (long j = 0; j < NX; ++j) { double pred = 0; if (this_order == 2) pred = 0.5 * ((outs[0][j] - m0[j]) / c.rks[0]);
        x[j] = (float)(st / s0 * x[j] - (1 - st) * c.h_phi_1 * m0[j] - (1 - st) * c.b_h * pred); } }
    lower = std::min(lower + 1, order);
    printf("step %3d/%d sigma %.5f  %.1fs\n", i + 1, steps, sch[i], std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count()); fflush(stdout); }
  std::vector<float> vfin(x.begin(), x.begin() + nvid), afin(x.begin() + nvid, x.end()), vn(noise.begin(), noise.begin() + nvid), an(noise.begin() + nvid, noise.end());
  out.add("video", {1, 48, T, lc.Hh, lc.Ww}, vfin); out.add("audio", {1, 64, La}, afin); out.add("noise.video", {1, 48, T, lc.Hh, lc.Ww}, vn); out.add("noise.audio", {1, 64, La}, an);
  out.add("traj.audio_x0", {steps, 64, La}, traj_audio); out.add("traj.x_t", {steps, (long)(nvid + naud)}, traj_x);
  out.meta = {{"mode", mode}, {"seed", argv[9]}, {"steps", argv[8]}, {"width", argv[5]}, {"height", argv[6]}, {"seconds", argv[7]}, {"cond", argv[2]}, {"neg", argv[3]}, {"cfg_video", std::to_string(s_v)}, {"cfg_audio", std::to_string(s_a)}};
  out.save(argv[4]); printf("saved %s  total %.1f min\n", argv[4], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 60); return 0; }
