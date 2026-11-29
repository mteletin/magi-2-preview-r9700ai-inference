// MAGI-2 turbo video decoder on the GPUs: validation and timing.
//   vdec_test validate <turbo_vae.safetensors> <oracle_dump.safetensors> [dev=0]
//       decodes the input of an oracle dump (oracle/oracle_turbo_decode.py) on one card and compares every stage of every chunk
//       with the fork's production run (g.*, bf16 on a GPU) and its fp32 run (f.*), then the 8-bit frames
//   vdec_test decode <turbo_vae.safetensors> <latents.safetensors> <out.rgb | -> [devs=0,1,2,3] [reps=1]
//       whole clip -> raw RGB24 frames; time and stage timers per card
#include "vdec.hpp"
using namespace vdec;
static std::vector<int> devlist(const char* s) { std::vector<int> d; for (const char* p = s; *p;) { d.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return d; }
static VF get(mref::SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); VF v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
// device tensor [F][H][W][C] against the oracle's [1][Cref][F][H][W] (Cref <= C: our last tensor is stored 16 wide)
static mref::Err cmp(const DT& t, const VF& ref) { const long n = t.vox(), Cr = (long)ref.size() / n; if (Cr * n != (long)ref.size() || Cr > t.C) return mref::Err{-1, -1, 0}; const std::vector<__bf16> b = down(t.p, t.n()); VF a((size_t)n * Cr), r((size_t)n * Cr);
  for (long c = 0; c < Cr; ++c) for (long i = 0; i < n; ++i) { a[i * Cr + c] = (float)b[i * t.C + c]; r[i * Cr + c] = ref[(size_t)c * n + i]; } return mref::compare(a.data(), r.data(), (long)a.size()); }
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see the header of rt/vdec_test.hip\n"); return 1; }
  const std::string mode = argv[1]; mref::Checkpoint ck{std::string(argv[2])};
  if (mode == "validate") { mref::SafetensorsFile D(argv[3]); Decoder E({argc > 4 ? atoi(argv[4]) : 0}); double t0 = now_ms(); E.build(ck); Card& k = *E.cards[0]; printf("decoder built in %.1f s, %.2f GB resident\n", (now_ms() - t0) / 1e3, k.resident / 1e9);
    auto& lt = D.tensors.at("in.latent"); const long F = lt.shape[2], h = lt.shape[3], w = lt.shape[4]; const VF lat = get(D, "in.latent"); int chunk = -1, shown = 0; double worst_g = 0, worst_f = 0; std::string last;
    k.tap = [&](const std::string& name, const DT& t) { if (name == "conv_in") ++chunk; const std::string kg = "g.c" + std::to_string(chunk) + "." + name, kf = "f.c" + std::to_string(chunk) + "." + name; if (!D.tensors.count(kg)) return;
      const mref::Err eg = cmp(t, get(D, kg)), ef = cmp(t, get(D, kf)); worst_g = std::max(worst_g, eg.rel); worst_f = std::max(worst_f, ef.rel);
      if (chunk == 0 || name == "conv_out") { printf("  c%d.%-14s vs bf16 run %.3e  vs fp32 %.3e%s", chunk, name.c_str(), eg.rel, ef.rel, ++shown % 2 == 0 ? "\n" : "   "); fflush(stdout); } };
    std::vector<unsigned char> rgb; const long nf = E.decode(lat.data(), F, h, w, rgb); const long np = nf * h * 16 * w * 16;
    for (const char* tag : {"g", "f"}) { const VF ref = get(D, std::string(tag) + ".decoded"); long diff = 0, mx = 0; double sum = 0;
      for (int c = 0; c < 3; ++c) for (long i = 0; i < np; ++i) { const int d = std::abs((int)rgb[i * 3 + c] - (int)mref::tvae::to_u8(ref[(size_t)c * np + i])); diff += d != 0; sum += d; mx = std::max<long>(mx, d); }
      printf("\n8-bit frames (%ld x %ldx%ld) vs the fork's %s run: mean %.4f levels, max %ld, %.2f%% of values differ", nf, w * 16, h * 16, tag[0] == 'g' ? "production bf16" : "fp32", sum / (3.0 * np), mx, 100.0 * diff / (3.0 * np)); }
    printf("\nworst stage: %.3e vs the bf16 run, %.3e vs fp32; device peak for a chunk %.2f GB\n", worst_g, worst_f, k.peak / 1e9); return 0; }
  if (mode == "decode" && argc >= 5) { mref::SafetensorsFile L(argv[3]); auto& vt = L.tensors.at("video"); const long F = vt.shape[2], h = vt.shape[3], w = vt.shape[4]; const std::vector<int> devs = devlist(argc > 5 ? argv[5] : "0,1,2,3"); const int reps = argc > 6 ? atoi(argv[6]) : 1;
    Decoder E(devs); double t0 = now_ms(); E.build(ck); printf("%zu card(s), decoder built in %.1f s, %.2f GB resident per card; latent %ldx%ldx%ld\n", devs.size(), (now_ms() - t0) / 1e3, E.cards[0]->resident / 1e9, F, h, w); fflush(stdout);
    std::vector<unsigned char> rgb; long nf = 0; for (int i = 0; i < reps; ++i) { nf = E.decode((const float*)vt.data, F, h, w, rgb); printf("decode %d: %ld frames %ldx%ld in %.2f s\n", i, nf, w * 16, h * 16, E.t_last); fflush(stdout); }
    for (auto& k : E.cards) { k->timing = true; k->tm.clear(); k->tm_order.clear(); } nf = E.decode((const float*)vt.data, F, h, w, rgb); printf("with stage timers: %.2f s\n", E.t_last);
    std::vector<std::string> names; for (auto& k : E.cards) for (auto& n : k->tm_order) if (std::find(names.begin(), names.end(), n) == names.end()) names.push_back(n);
    printf("%-22s", "stage (ms)"); for (size_t r = 0; r < E.cards.size(); ++r) printf("   card %zu", r); printf("\n"); for (auto& n : names) { printf("%-22s", n.c_str()); for (auto& k : E.cards) printf(" %8.0f", k->tm.count(n) ? k->tm[n] : 0.0); printf("\n"); }
    printf("%-22s", "peak device GB"); for (auto& k : E.cards) printf(" %8.2f", k->peak / 1e9); printf("\n");
    if (strcmp(argv[4], "-")) { FILE* f = fopen(argv[4], "wb"); if (!f) { perror(argv[4]); return 1; } fwrite(rgb.data(), 1, rgb.size(), f); fclose(f); printf("%ld frames RGB24 -> %s\n", nf, argv[4]); } return 0; }
  fprintf(stderr, "bad arguments\n"); return 1; }
