// TP4 engine (engine4.hpp): bit-exact validation against the single-GPU engine, and timing.
//   tp4_test <ckpt_dir> <cond.st> <neg.st> validate [W=256 H=144 secs=10]   both prompt layouts; every layer's stream state and the output must be identical
//   tp4_test <ckpt_dir> <cond.st> <neg.st> bench <W> <H> <secs> [reps=2]     random latents, wall time per forward and per-rank stage timers
#include "engine4.hpp"
#include <atomic>
#include <random>
using namespace m2;
int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: tp4_test <ckpt_dir> <cond.st> <neg.st> validate|bench [W H secs] [reps]\n"); return 2; }
  const bool bench = std::string(argv[4]) == "bench"; const long Wd = argc > 5 ? atol(argv[5]) : 256, Ht = argc > 6 ? atol(argv[6]) : 144; const double secs = argc > 7 ? atof(argv[7]) : 10.0; const int reps = argc > 8 ? atoi(argv[8]) : 2;
  mref::Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); mref::SafetensorsFile C(argv[2]), Ng(argv[3]);
  auto getf = [](mref::SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); VF v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }; VF cond = getf(C, "cond"), neg = getf(Ng, "cond"); const VF* txt[2] = {&cond, &neg};
  const long Tl = (long)((std::lround(secs * 25.0) - 1) / 8 + 1), La = std::lround(secs * 25.0); std::vector<Layout> lays = {{Tl, Ht / 16, Wd / 16, La, C.tensors.at("cond").shape[1]}, {Tl, Ht / 16, Wd / 16, La, Ng.tensors.at("cond").shape[1]}};
  // env MAGI2_REFS=<refs.st>: reference images on both layouts
  Refs refs; if (getenv("MAGI2_REFS")) { mref::SafetensorsFile RF(getenv("MAGI2_REFS")); refs = load_refs(RF, RF.tensors.count("ref_token_0") ? RF : C, lays[0]); lays[1].refs = lays[0].refs; cond.insert(cond.end(), refs.tokens.begin(), refs.tokens.end()); neg.insert(neg.end(), refs.tokens.begin(), refs.tokens.end()); printf("%zu reference image(s), %ld extra video rows\n", lays[0].refs.size(), lays[0].ref_rows()); }
  const long Nv = Tl * lays[0].Hh * lays[0].Ww; std::mt19937 rg(7); std::normal_distribution<float> nd(0, 1); VF video(48 * Nv), audio(64 * La); for (auto& v : video) v = nd(rg); for (auto& v : audio) v = nd(rg);
  printf("%ldx%ld %.1f s: %ld video tokens, audio %ld, text %ld (cond) / %ld (uncond)\n", Wd, Ht, secs, Nv, La, lays[0].Lt, lays[1].Lt); fflush(stdout);
  const int devs[NR] = {0, 1, 2, 3}; double t0 = now_ms(); Engine4 E4(ck, devs); E4.set_layouts(lays); E4.set_refs(refs.rows); printf("4 ranks built in %.1f s, %.2f GB resident each\n", (now_ms() - t0) / 1000, E4.res[0]->resident_bytes / 1e9);
  if (bench) { const double res = getenv("TP4_RESERVE_GB") ? atof(getenv("TP4_RESERVE_GB")) : 2.5; t0 = now_ms(); const int nc = getenv("TP4_CACHE") ? E4.cache_experts((size_t)(res * 1e9), getenv("TP4_PIN") != nullptr) : 0; printf("expert cache (env TP4_CACHE=1, TP4_PIN=1; off by default: no gain once uploads run on a non-blocking stream) set up in %.1f s; ", (now_ms() - t0) / 1000); printf("expert cache: %d of 36 MoE layers stay on the cards (%.1f GB reserve per card)\n", nc, res); }
  for (int r = 0; r < NR; ++r) { CHECK(hipSetDevice(devs[r])); size_t fr, tt; CHECK(hipMemGetInfo(&fr, &tt)); printf("  GPU %d: %.1f GB in use", devs[r], (tt - fr) / 1e9); } printf("\n"); fflush(stdout);
  if (bench) { VF vo, ao, vo1, ao1;
    for (int i = 0; i < 2; ++i) for (int r = 0; r < reps; ++r) { t0 = now_ms(); E4.forward(i, video.data(), audio.data(), txt[i]->data(), 874.0f, vo, ao); const double ms = now_ms() - t0; double s2 = 0; for (float v : vo) s2 += (double)v * v;
        printf("%s forward %d alone: %.2f s wall (video output rms %.4f)\n", i ? "uncond" : "cond", r, ms / 1000, std::sqrt(s2 / vo.size())); fflush(stdout); }
    for (int r = 0; r < reps + 1; ++r) { t0 = now_ms(); E4.forward_pair(video.data(), audio.data(), cond.data(), neg.data(), 874.0f, vo, ao, vo1, ao1); const double ms = now_ms() - t0; double s2 = 0, s3 = 0; for (float v : vo) s2 += (double)v * v; for (float v : vo1) s3 += (double)v * v;
      printf("cond + uncond interleaved, pass %d: %.2f s wall for the pair = one sampler step (video output rms %.4f / %.4f)\n", r, ms / 1000, std::sqrt(s2 / vo.size()), std::sqrt(s3 / vo1.size())); fflush(stdout); }
    for (auto& c : E4.seq[0]->cx) c->timing = true; for (auto& rs : E4.res) rs->async_load = false; E4.forward(0, video.data(), audio.data(), cond.data(), 874.0f, vo, ao);
    printf("stage timers, one cond forward alone, ms per rank (every stage is drained before and after, so exchanges include waiting for the slowest rank):\n"); double tot[NR] = {0, 0, 0, 0};
    for (auto& nm : E4.seq[0]->cx[0]->tm_order) { printf("  %-36s", nm.c_str()); for (int r = 0; r < NR; ++r) { const double v = E4.seq[0]->cx[r]->tm[nm]; tot[r] += v; printf(" %9.1f", v); } printf("\n"); }
    printf("  %-36s", "TOTAL"); for (int r = 0; r < NR; ++r) printf(" %9.1f", tot[r]); printf("\n"); return 0; }
  // ---- validate: same inputs through the single-GPU engine and the TP4 engine
  CHECK(hipSetDevice(0)); Engine E1(ck, 0); E1.build(); E1.set_layouts(lays); E1.set_refs(refs.rows); bool all_ok = true; VF v1s[2], a1s[2];
  for (int i = 0; i < 2; ++i) { const Layout& lay = lays[i]; const long N = lay.tokens(); const size_t SN = (size_t)N * WIDTH; std::vector<std::vector<__bf16>> ref(41); VF& v1 = v1s[i]; VF& a1 = a1s[i]; VF v4, a4;
    CHECK(hipSetDevice(0)); E1.use(i); t0 = now_ms(); E1.forward(video.data(), audio.data(), txt[i]->data(), 874.0f, v1, a1, [&](int li) { ref[li + 1] = down(E1.d_x, SN); }); const double t1 = now_ms() - t0;
    std::vector<std::atomic<long>> bad(41); for (auto& b : bad) b = 0; Shared4& S = E4.seq[i]->S;
    S.hook = [&](int li, int r) { Ctx4& k = *E4.seq[i]->cx[r]; std::vector<__bf16> loc((size_t)k.my->n * WIDTH); k.d2h(loc.data(), k.x, loc.size() * 2); const __bf16* rf = ref[li + 1].data() + (size_t)k.my->r0 * WIDTH; long b = 0; for (size_t j = 0; j < loc.size(); ++j) b += memcmp(&loc[j], &rf[j], 2) != 0; bad[li + 1] += b; };
    t0 = now_ms(); E4.forward(i, video.data(), audio.data(), txt[i]->data(), 874.0f, v4, a4); const double t4 = now_ms() - t0; S.hook = nullptr;
    long first = -1, total = 0; for (int l = 0; l < 41; ++l) { total += bad[l]; if (bad[l] && first < 0) first = l; }
    long vb = 0, ab = 0; for (size_t j = 0; j < v1.size(); ++j) vb += memcmp(&v1[j], &v4[j], 4) != 0; for (size_t j = 0; j < a1.size(); ++j) ab += memcmp(&a1[j], &a4[j], 4) != 0;
    printf("%s prompt, %ld tokens (rank rows:", i ? "uncond" : "cond", N); for (int r = 0; r < NR; ++r) printf(" %ld", S.lay.rk[r].n); printf("): stream state after pre-adapter + 40 layers: %ld mismatching values of %zu", total, SN * 41);
    if (first >= 0) { printf("  [first at %s; per stage:", first == 0 ? "pre-adapter" : ("layer " + std::to_string(first - 1)).c_str()); for (int l = first; l < std::min<long>(41, first + 4); ++l) printf(" %ld", bad[l].load()); printf(" ...]"); }
    printf("; output: video %ld / %zu, audio %ld / %zu differ   (1 GPU %.2f s incl. state downloads, 4 GPUs %.2f s)\n", vb, v1.size(), ab, a1.size(), t1 / 1000, t4 / 1000); fflush(stdout); all_ok = all_ok && !total && !vb && !ab; }
  // both sequences interleaved on the four cards: outputs must again be identical to the single-GPU ones
  const int pair_reps = getenv("TP4_PAIR_REPS") ? atoi(getenv("TP4_PAIR_REPS")) : 3;   // more passes = a stress test of the shared expert slots
  for (int rep2 = 0; rep2 < pair_reps; ++rep2) { VF v0, a0, v1, a1; t0 = now_ms(); E4.forward_pair(video.data(), audio.data(), cond.data(), neg.data(), 874.0f, v0, a0, v1, a1); const double tp = now_ms() - t0; long bad = 0;
    for (size_t j = 0; j < v0.size(); ++j) bad += memcmp(&v0[j], &v1s[0][j], 4) != 0; for (size_t j = 0; j < a0.size(); ++j) bad += memcmp(&a0[j], &a1s[0][j], 4) != 0; for (size_t j = 0; j < v1.size(); ++j) bad += memcmp(&v1[j], &v1s[1][j], 4) != 0; for (size_t j = 0; j < a1.size(); ++j) bad += memcmp(&a1[j], &a1s[1][j], 4) != 0;
    printf("cond + uncond interleaved (pass %d): %ld output values differ from the single-GPU forwards   (%.2f s for the pair)\n", rep2, bad, tp / 1000); fflush(stdout); all_ok = all_ok && !bad; }
  printf(all_ok ? "TP4 == single GPU, bit for bit\n" : "MISMATCH\n"); return all_ok ? 0 : 1; }
