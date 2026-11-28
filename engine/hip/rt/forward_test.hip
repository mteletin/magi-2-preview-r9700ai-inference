// MAGI-2 single-GPU engine: validation against the CPU reference and timing.
//   forward_test <ckpt_dir> <cond.st> <final.st> <states.f32> [W=256 H=144 secs=10 sigma=0.99986]
//       final.st: in.video, in.audio, out.video, out.audio of one CPU forward; states.f32: raw fp32 [41][N][12288] (state after the
//       pre-adapter and after every layer), both written by ref/tools/magi2_layer_dump with MAGI2_DUMP_STATES.
//       (1) expert repack vs host conversion, (2) every layer on the CPU's input state (teacher forced), (3) free-running forward.
//   forward_test <ckpt_dir> <cond.st> bench <W> <H> <secs> [reps=2]      random latents, timing breakdown
#include "engine1.hpp"
#include <random>
using namespace m2;
static long GNv[3];
static int mod_of(long t) { return t < GNv[0] ? 0 : (t < GNv[0] + GNv[1] ? 1 : 2); }
struct Err { double e[3], upd; };
static Err err(const VF& got, const float* ref, const float* prev, long T, long Wd) { double d[3] = {0, 0, 0}, r[3] = {0, 0, 0}, u = 0;
  std::vector<double> dd(T), rr(T), uu(T); par_for(T, [&](long t) { double a = 0, b = 0, c = 0; for (long w = 0; w < Wd; ++w) { const double e = (double)got[t * Wd + w] - ref[t * Wd + w]; a += e * e; b += (double)ref[t * Wd + w] * ref[t * Wd + w]; if (prev) { const double q = (double)ref[t * Wd + w] - prev[t * Wd + w]; c += q * q; } } dd[t] = a; rr[t] = b; uu[t] = c; });
  double da = 0; for (long t = 0; t < T; ++t) { d[mod_of(t)] += dd[t]; r[mod_of(t)] += rr[t]; u += uu[t]; da += dd[t]; }
  Err o; for (int m = 0; m < 3; ++m) o.e[m] = 100 * std::sqrt(d[m] / std::max(r[m], 1e-300)); o.upd = prev ? 100 * std::sqrt(da / std::max(u, 1e-300)) : 0; return o; }
static void relcos(const char* nm, const VF& a, const VF& b) { double d = 0, r = 0, ab = 0, aa = 0; for (size_t i = 0; i < a.size(); ++i) { const double e = (double)a[i] - b[i]; d += e * e; r += (double)b[i] * b[i]; ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; }
  printf("  %-16s rel err %7.3f %%   cosine %.5f\n", nm, 100 * std::sqrt(d / r), ab / std::sqrt(aa * r)); }
static void print_tm(Engine& E, int nfwd) { double tot = 0; for (auto& k : E.tm_order) tot += E.tm[k]; printf("  per forward (ms), synchronised stage timers:\n"); for (auto& k : E.tm_order) printf("    %-40s %10.1f  %5.1f%%\n", k.c_str(), E.tm[k] / nfwd, 100 * E.tm[k] / tot); printf("    %-40s %10.1f\n", "TOTAL", tot / nfwd); }

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: forward_test <ckpt_dir> <cond.st> <final.st> <states.f32> [W H secs] | <ckpt_dir> <cond.st> bench <W> <H> <secs> [reps]\n"); return 2; }
  const bool bench = std::string(argv[3]) == "bench"; const long Wd = bench ? atol(argv[4]) : (argc > 5 ? atol(argv[5]) : 256), Ht = bench ? atol(argv[5]) : (argc > 6 ? atol(argv[6]) : 144); const double secs = bench ? atof(argv[6]) : (argc > 7 ? atof(argv[7]) : 10.0); const float sigma = (!bench && argc > 8) ? (float)atof(argv[8]) : 0.99986f;
  mref::Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); mref::SafetensorsFile C(argv[2]);
  auto getf = [](mref::SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); VF v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; };
  VF cond = getf(C, "cond"); Layout lay{(long)((std::lround(secs * 25.0) - 1) / 8 + 1), Ht / 16, Wd / 16, std::lround(secs * 25.0), C.tensors.at("cond").shape[1]};
  // env MAGI2_REFS=<refs.st>: reference images in the layout (the CPU dump must have been made with the same file)
  Refs refs; if (getenv("MAGI2_REFS")) { mref::SafetensorsFile RF(getenv("MAGI2_REFS")); refs = load_refs(RF, RF.tensors.count("ref_token_0") ? RF : C, lay); cond.insert(cond.end(), refs.tokens.begin(), refs.tokens.end()); printf("%zu reference image(s), %ld extra video rows\n", lay.refs.size(), lay.ref_rows()); }
  const long N = lay.tokens(), Nv = lay.T * lay.Hh * lay.Ww, La = lay.La; { const Groups g = lay.groups(); GNv[0] = g.n[0]; GNv[1] = g.n[1]; GNv[2] = g.n[2]; }
  printf("%ldx%ld, %.1f s: %ld tokens (video %ld, audio %ld, text %ld)\n", Wd, Ht, secs, N, GNv[0], GNv[1], GNv[2]); fflush(stdout);
  Engine E(ck); double t0 = now_ms(); E.build(); printf("resident weights built and uploaded in %.1f s: %.2f GB on the device\n", (now_ms() - t0) / 1000, E.resident_bytes / 1e9); fflush(stdout);
  E.set_layout(lay); E.set_refs(refs.rows); size_t fr, tt; CHECK(hipMemGetInfo(&fr, &tt)); printf("device memory in use after allocation: %.1f GB of %.1f GB\n", (tt - fr) / 1e9, tt / 1e9); fflush(stdout);
  if (bench) { const int reps = argc > 7 ? atoi(argv[7]) : 2; std::mt19937 rg(7); std::normal_distribution<float> nd(0, 1); VF video(48 * Nv), audio(64 * La), vo, ao; for (auto& v : video) v = nd(rg); for (auto& v : audio) v = nd(rg);
    for (int r = 0; r < reps; ++r) { E.timing = false; E.t_load_wait = 0; t0 = now_ms(); E.forward(video.data(), audio.data(), cond.data(), 999.0f, vo, ao); const double ms = now_ms() - t0; double s2 = 0; for (float v : vo) s2 += (double)v * v; printf("forward %d: %.2f s wall, of which %.2f s waiting for expert weights (video output rms %.4f)\n", r, ms / 1000, E.t_load_wait / 1000, std::sqrt(s2 / vo.size())); fflush(stdout); }
    E.timing = true; E.async_load = false; E.slot_layer[0] = E.slot_layer[1] = -1; E.tm.clear(); E.tm_order.clear(); E.forward(video.data(), audio.data(), cond.data(), 999.0f, vo, ao); print_tm(E, 1); return 0; }
  // ---- (1) repack on the device vs the host conversion (layer 2, a few experts)
  { E.load_experts(2); CHECK(hipDeviceSynchronize()); const DevLayer& d = E.L[2]; long bad = 0, cnt = 0;
    for (long e : {0L, 1L, 255L, 256L, 1777L, 3071L}) { auto gu = down(E.d_wgu + e * GUS, GUS); auto dn = down(E.d_wd + e * DNS, DNS);
      for (int n = 0; n < DEXP; ++n) for (int k = 0; k < 256; ++k) { const int kk = 16 * (k % 16) + k / 16, rg = (n / 16) * 32 + n % 16, ru = rg + 16;
        bad += gu[((size_t)(rg / 256) * 4 + kk / 64) * (256 * 64) + (size_t)(rg % 256) * 64 + kk % 64] != d.hG[((size_t)e * DEXP + n) * 256 + k]; bad += gu[((size_t)(ru / 256) * 4 + kk / 64) * (256 * 64) + (size_t)(ru % 256) * 64 + kk % 64] != d.hU[((size_t)e * DEXP + n) * 256 + k]; cnt += 2; }
      for (int n = 0; n < 256; ++n) for (int k = 0; k < DEXP; ++k) { const int kin = k % 256, kk = (k / 256) * 256 + 16 * (kin % 16) + kin / 16; bad += dn[(size_t)(kk / 64) * (256 * 64) + (size_t)n * 64 + kk % 64] != d.hD[((size_t)e * 256 + n) * DEXP + k]; ++cnt; } }
    printf("(1) expert repack on the device vs host conversion: %ld mismatches of %ld bytes checked\n", bad, cnt); fflush(stdout); }
  // ---- (2) every layer on the CPU's input state
  mref::SafetensorsFile FF(argv[3]); const VF vid = getf(FF, "in.video"), aud = getf(FF, "in.audio"), ovC = getf(FF, "out.video"), oaC = getf(FF, "out.audio");
  FILE* fs = fopen(argv[4], "rb"); if (!fs) { fprintf(stderr, "cannot open %s\n", argv[4]); return 1; } const size_t SN = (size_t)N * WIDTH; VF prev(SN), next(SN);
  auto rd = [&](int i, VF& v) { fseeko(fs, (off_t)i * SN * 4, SEEK_SET); if (fread(v.data(), 4, SN, fs) != SN) { fprintf(stderr, "short read of state %d\n", i); exit(1); } };
  printf("(2) each layer alone on the CPU reference's input state: error of the state after the layer, %% (video | audio | text), and relative to the size of the layer's update\n");
  rd(0, prev); double worst[3] = {0, 0, 0}, mean[3] = {0, 0, 0};
  for (int li = 0; li < 40; ++li) { rd(li + 1, next); upl(E.d_x, to_bf(prev.data(), SN)); t0 = now_ms(); E.layer_isolated(li); CHECK(hipDeviceSynchronize()); const double ms = now_ms() - t0;
    const Err e = err(bf_down(E.d_x, SN), next.data(), prev.data(), N, WIDTH); for (int m = 0; m < 3; ++m) { worst[m] = std::max(worst[m], e.e[m]); mean[m] += e.e[m] / 40; }
    printf("  L%02d %-5s  %7.3f | %7.3f | %7.3f    vs update %6.2f %%    %7.1f ms\n", li, E.L[li].mm ? "dense" : "MoE", e.e[0], e.e[1], e.e[2], e.upd, ms); fflush(stdout); prev.swap(next); }
  printf("  mean %7.3f | %7.3f | %7.3f     worst %7.3f | %7.3f | %7.3f\n", mean[0], mean[1], mean[2], worst[0], worst[1], worst[2]);
  // ---- (3) free-running forward
  printf("(3) free-running forward on the GPU from the same latents: state error vs the CPU reference after each layer, %% (video | audio | text)\n"); VF vo, ao;
  E.forward(vid.data(), aud.data(), cond.data(), sigma * 1000.0f, vo, ao, [&](int li) { rd(li + 1, next); const Err e = err(bf_down(E.d_x, SN), next.data(), nullptr, N, WIDTH); if (li < 4 || li % 4 == 3 || li >= 36) printf("  after %-4s %7.3f | %7.3f | %7.3f\n", li < 0 ? "pre" : ("L" + std::to_string(li)).c_str(), e.e[0], e.e[1], e.e[2]); fflush(stdout); });
  printf("  model output (velocity) vs CPU reference:\n"); relcos("video", vo, ovC); relcos("audio", ao, oaC);
  E.timing = true; E.async_load = false; E.slot_layer[0] = E.slot_layer[1] = -1; E.forward(vid.data(), aud.data(), cond.data(), sigma * 1000.0f, vo, ao); print_tm(E, 1);
  return 0; }
