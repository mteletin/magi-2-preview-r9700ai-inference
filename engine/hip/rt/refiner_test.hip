// MAGI-2 refiner on the GPUs: validation and timing.
//   refiner_test validate <refiner.safetensors> <cpu_dump.safetensors> [devs=0]
//       forward on the inputs of a CPU reference dump (ref/tools/refiner_validate dump); compares the state after the pre-adapter
//       and after every layer, and the output, with the fp32 reference
//   refiner_test same <refiner.safetensors> <T> <H> <W> <Lt> <devsA> <devsB>
//       same random input on two card sets (e.g. 0 and 0,1,2,3): every layer state and the output must be bit-identical
//   refiner_test bench <refiner.safetensors> <T> <H> <W> <Lt> [devs=0,1,2,3] [reps=2]
//       random input at a latent shape (1080p: 63 68 120), stage timers per card
#include "refiner.hpp"
#include <random>
using namespace rf;
static std::vector<int> devlist(const char* s) { std::vector<int> d; for (const char* p = s; *p;) { d.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return d; }
static VF get(mref::SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); VF v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
// state of the whole sequence in reference order (video raster, then text), from the cards' rows
static VF gather_state(Refiner& E, bool with_mlp, std::mutex& mu, VF& acc, int rank) { Rank& k = *E.cards[rank]; const VF h = k.state(with_mlp); const long Nv = E.geo.T * E.geo.H * E.geo.W, Lt = k.q->Lt;
  std::lock_guard<std::mutex> l(mu); if (acc.empty()) acc.assign((size_t)(Nv + Lt) * HID, 0.0f);
  for (long s = 0; s < k.G.vrows; ++s) if (k.G.tok[s] >= 0) memcpy(&acc[(size_t)k.G.tok[s] * HID], &h[(size_t)s * HID], HID * 4);
  if (rank == 0) memcpy(&acc[(size_t)Nv * HID], &h[(size_t)k.G.vrows * HID], (size_t)Lt * HID * 4);
  return h; }
static void print_timers(Refiner& E, double wall_ms) { std::vector<std::string> names; for (auto& k : E.cards) for (auto& n : k->tm_order) if (std::find(names.begin(), names.end(), n) == names.end()) names.push_back(n);
  printf("%-34s", "stage (ms per forward)"); for (int r = 0; r < E.R(); ++r) printf("   card %d", r); printf("\n");
  for (auto& n : names) { printf("%-34s", n.c_str()); for (auto& k : E.cards) printf(" %8.0f", k->tm.count(n) ? k->tm[n] : 0.0); printf("\n"); }
  printf("%-34s", "sum"); for (auto& k : E.cards) { double s = 0; for (auto& kv : k->tm) s += kv.second; printf(" %8.0f", s); } printf("    wall %.0f ms\n", wall_ms); }
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see the header of rt/refiner_test.hip\n"); return 1; }
  const std::string mode = argv[1]; mref::Checkpoint ck{std::string(argv[2])};
  // experiment switches: RF_ROW="q", "u", "qu" (default) or "-": which of the QKV / up-gate inputs use one activation scale per row; RF_WEIGHTS="w0,w1,w2,w3" (relative speed of the parts' cards)
  const std::string rowm = getenv("RF_ROW") ? getenv("RF_ROW") : "qu"; std::vector<double> wts; if (getenv("RF_WEIGHTS")) for (const char* p = getenv("RF_WEIGHTS"); *p;) { wts.push_back(atof(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
  auto tune = [&](Refiner& E) { E.set_row_scales(rowm.find('q') != std::string::npos, rowm.find('u') != std::string::npos); E.weights = wts; if (rowm != "qu" || !wts.empty()) printf("switches: row scales '%s', %zu weights\n", rowm.c_str(), wts.size()); };
  if (mode == "validate") { mref::SafetensorsFile Dm(argv[3]); const std::vector<int> devs = devlist(argc > 4 ? argv[4] : "0"); auto& vt = Dm.tensors.at("in.video"); auto& ct = Dm.tensors.at("in.context");
    const long T = vt.shape[2], H = vt.shape[3], W = vt.shape[4], Lt = ct.shape[1], Nv = T * H * W, N = Nv + Lt; const VF video = get(Dm, "in.video"), ctx = get(Dm, "in.context");
    Refiner E(ck, devs); double t0 = now_ms(); E.build(); printf("%d card(s), resident %.2f GB per card, built in %.1f s\n", E.R(), E.cards[0]->resident / 1e9, (now_ms() - t0) / 1e3);
    tune(E); E.set_shape(T, H, W, {Lt}); E.set_text(0, ctx.data()); printf("latent %ldx%ldx%ld + %ld text tokens; columns along axis %d: %d, part sizes in tiles %d|%d|%d|%d, %d tiles per column\n", T, H, W, Lt, E.geo.ax, E.geo.ncol, (int)E.geo.P[1], (int)(E.geo.P[2] - E.geo.P[1]), (int)(E.geo.P[3] - E.geo.P[2]), (int)(E.geo.P[4] - E.geo.P[3]), E.geo.cpb);
    std::mutex mu; std::map<int, VF> acc; std::map<int, int> seen;
    E.S.hook = [&](int li, int rank) { VF* a; { std::lock_guard<std::mutex> l(mu); a = &acc[li]; } gather_state(E, li >= 0, mu, *a, rank); bool done; { std::lock_guard<std::mutex> l(mu); done = ++seen[li] == E.R(); }
      if (done) { char nm[32]; if (li < 0) snprintf(nm, sizeof nm, "pre.out"); else snprintf(nm, sizeof nm, "layer%02d.out", li); const VF ref = get(Dm, nm); const mref::Err ev = mref::compare(a->data(), ref.data(), Nv * HID), et = mref::compare(a->data() + Nv * HID, ref.data() + Nv * HID, Lt * HID);
        printf("%-8s state vs fp32 reference: video rel %.4f%% (cos %.6f)   text rel %.4f%%\n", li < 0 ? "pre" : nm, 100 * ev.rel, ev.cos, 100 * et.rel); fflush(stdout); std::lock_guard<std::mutex> l(mu); acc.erase(li); } };
    VF out; t0 = now_ms(); E.forward(0, video.data(), out); const double tf = now_ms() - t0; const VF ro = get(Dm, "out.video"); const mref::Err eo = mref::compare(out.data(), ro.data(), (long)out.size());
    printf("output (video velocity) vs fp32 reference: rel %.4f%%  cos %.6f   (%ld tokens, forward with hooks %.1f s)\n", 100 * eo.rel, eo.cos, N, tf / 1e3); return 0; }
  if (mode == "same" && argc >= 9) { const long T = atol(argv[3]), H = atol(argv[4]), W = atol(argv[5]), Lt = atol(argv[6]), Nv = T * H * W; std::mt19937_64 rg(7); std::normal_distribution<float> nd(0, 1); VF video((size_t)48 * Nv), ctx((size_t)Lt * 5120); for (auto& v : video) v = nd(rg); for (auto& v : ctx) v = 0.5f * nd(rg);
    std::vector<std::map<int, VF>> st(2); VF out[2];
    for (int e = 0; e < 2; ++e) { Refiner E(ck, devlist(argv[7 + e])); E.build(); tune(E); E.set_shape(T, H, W, {Lt}); E.set_text(0, ctx.data()); std::mutex mu; std::map<int, VF>& acc = st[e];
      E.S.hook = [&](int li, int rank) { VF* a; { std::lock_guard<std::mutex> l(mu); a = &acc[li]; } gather_state(E, li >= 0, mu, *a, rank); };
      const double t0 = now_ms(); E.forward(0, video.data(), out[e]); printf("cards %s: forward %.1f s\n", argv[7 + e], (now_ms() - t0) / 1e3); fflush(stdout); E.clear_shape(); }
    long bad = 0; for (auto& kv : st[0]) { long d = 0; const VF& a = kv.second; const VF& b = st[1][kv.first]; for (size_t i = 0; i < a.size(); ++i) d += memcmp(&a[i], &b[i], 4) != 0; if (d) printf("layer %d: %ld of %zu state values differ\n", kv.first, d, a.size()); bad += d; }
    long d = 0; for (size_t i = 0; i < out[0].size(); ++i) d += memcmp(&out[0][i], &out[1][i], 4) != 0; bad += d;
    printf("output: %ld of %zu values differ\n%s\n", d, out[0].size(), bad ? "DIFFERENT" : "cards A == cards B, bit for bit (every layer state and the output)"); return bad ? 2 : 0; }
  if (mode == "bench" && argc >= 7) { const long T = atol(argv[3]), H = atol(argv[4]), W = atol(argv[5]), Lt = atol(argv[6]), Nv = T * H * W; const std::vector<int> devs = devlist(argc > 7 ? argv[7] : "0,1,2,3"); const int reps = argc > 8 ? atoi(argv[8]) : 2;
    std::mt19937_64 rg(7); std::normal_distribution<float> nd(0, 1); VF video((size_t)48 * Nv), ctx((size_t)Lt * 5120); for (auto& v : video) v = nd(rg); for (auto& v : ctx) v = 0.5f * nd(rg);
    Refiner E(ck, devs); double t0 = now_ms(); E.build(); printf("%d card(s), resident %.2f GB per card, built in %.1f s\n", E.R(), E.cards[0]->resident / 1e9, (now_ms() - t0) / 1e3); fflush(stdout);
    tune(E); t0 = now_ms(); E.set_shape(T, H, W, {Lt}); E.set_text(0, ctx.data()); printf("latent %ldx%ldx%ld (%ld video tokens) + %ld text tokens, layout in %.1f s; rows per card:", T, H, W, Nv, Lt, (now_ms() - t0) / 1e3); for (auto& k : E.cards) printf(" %ld", k->q->rows); printf("\n");
    for (auto& k : E.cards) { CHECK(hipSetDevice(k->dev)); size_t fr = 0, tt = 0; CHECK(hipMemGetInfo(&fr, &tt)); printf("card %d (device %d): %.2f GB in use\n", k->me, k->dev, (tt - fr) / 1e9); }
    VF out; for (int i = 0; i < reps; ++i) { t0 = now_ms(); E.forward(0, video.data(), out); printf("forward %d: %.2f s\n", i, (now_ms() - t0) / 1e3); fflush(stdout); }
    E.set_timing(true); t0 = now_ms(); E.forward(0, video.data(), out); print_timers(E, now_ms() - t0); double s = 0; for (float v : out) s += (double)v * v; printf("output rms %.4f\n", std::sqrt(s / out.size())); return 0; }
  fprintf(stderr, "bad arguments\n"); return 1; }
