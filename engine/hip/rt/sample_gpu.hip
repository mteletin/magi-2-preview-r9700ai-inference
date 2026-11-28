// MAGI-2 text-to-audio+video sampling on the single-GPU engine: flow-UniPC (bh2, order 2), flow_unipc schedule (shift 7), dual CFG
// (video s_v, audio s_a) on the two forwards per step. The sampler arithmetic runs on the host in fp32/double exactly as
// ref/tools/magi2_sample.cpp (verified against the fork, C055); only the two model forwards per step run on the GPU.
// usage: sample_gpu <ckpt_dir> <cond.st> <neg.st> <out.st> <W> <H> <seconds> <steps> <seed> [s_video=5] [s_audio=7] [gpus=0] [refs.st]
//   refs.st: reference images: ref_latent_k = normalised Wan 2.2 latent of image k (oracle/oracle_ref_encode.py). Their pooled "<Figure k+1>"
//   text features ref_token_k are read from cond.st (te_encode writes them when asked for figures) unless refs.st has them too.
//   References go on both guidance forwards, as in SandAI's pipeline.
//   gpus: "0" = both forwards on one GPU, one after the other; "0,1" = cond forward on GPU 0 and uncond forward on GPU 1 at the same time
//   (two complete engines; no traffic between the GPUs); "0,1,2,3" = every forward split across the four GPUs (TP4, engine4.hpp).
//   All three give bit-identical latents.
#include "engine4.hpp"
#include "sampler.hpp"
#include "mref/st_write.hpp"
#include <memory>
#include <random>
#include <cstring>
using namespace m2;
int main(int argc, char** argv) {
  if (argc < 10) { fprintf(stderr, "usage: sample_gpu <ckpt_dir> <cond.st> <neg.st> <out.st> <W> <H> <seconds> <steps> <seed> [s_video=5] [s_audio=7]\n"); return 2; }
  const long Wd = atol(argv[5]), Ht = atol(argv[6]); const double secs = atof(argv[7]); const int steps = atoi(argv[8]); const uint64_t seed = strtoull(argv[9], 0, 10); const float s_v = argc > 10 ? atof(argv[10]) : 5.0f, s_a = argc > 11 ? atof(argv[11]) : 7.0f;
  mref::Checkpoint ck(argv[1], "magi2_preview_int8_convrot.safetensors.index.json"); mref::SafetensorsFile C(argv[2]), Ng(argv[3]);
  auto getf = [](mref::SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); VF v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }; VF cond = getf(C, "cond"), neg = getf(Ng, "cond");
  const long Tl = (long)((std::lround(secs * 25.0) - 1) / 8 + 1), La = std::lround(secs * 25.0); Layout lc{Tl, Ht / 16, Wd / 16, La, C.tensors.at("cond").shape[1]}, lu{Tl, Ht / 16, Wd / 16, La, Ng.tensors.at("cond").shape[1]};
  mref::magi2::Refs refs; if (argc > 13 && strcmp(argv[13], "-")) { mref::SafetensorsFile RF(argv[13]); refs = mref::magi2::load_refs(RF, RF.tensors.count("ref_token_0") ? RF : C, lc); lu.refs = lc.refs; cond.insert(cond.end(), refs.tokens.begin(), refs.tokens.end()); neg.insert(neg.end(), refs.tokens.begin(), refs.tokens.end());
    printf("%zu reference image(s): %ld extra video rows\n", lc.refs.size(), lc.ref_rows()); }
  const long Nv = Tl * lc.Hh * lc.Ww, nvid = 48 * Nv, naud = 64 * La, NX = nvid + naud;
  printf("GPU engine  %ldx%ld %.2fs -> latent T=%ld H=%ld W=%ld (%ld video tokens), audio %ld, text cond %ld / neg %ld; steps %d seed %lu cfg v%.1f a%.1f\n", Wd, Ht, secs, Tl, lc.Hh, lc.Ww, Nv, La, lc.Lt, lu.Lt, steps, (unsigned long)seed, s_v, s_a); fflush(stdout);
  int g0 = 0, g1 = -1, ng = 1; if (argc > 12) { g0 = atoi(argv[12]); const char* c = strchr(argv[12], ','); if (c) g1 = atoi(c + 1); for (const char* q = argv[12]; *q; ++q) ng += *q == ','; } const bool four = ng == 4, two = !four && g1 >= 0 && g1 != g0;
  const double tb = now_ms(); std::unique_ptr<Engine> E0, E1; std::unique_ptr<Engine4> E4;
  if (four) { int dv[NR]; const char* q = argv[12]; for (int r = 0; r < NR; ++r) { dv[r] = atoi(q); q = strchr(q, ',') ? strchr(q, ',') + 1 : q; } E4.reset(new Engine4(ck, dv)); E4->set_layouts({lc, lu}); E4->set_refs(refs.rows); printf("TP4 engine ready %.1f s (%.2f GB resident per card), GPUs %s\n", (now_ms() - tb) / 1000, E4->res[0]->resident_bytes / 1e9, argv[12]); fflush(stdout); } else {
  // engines are built one after the other: they share the checkpoint reader, which is not thread-safe while it maps shards
  E0.reset(new Engine(ck, g0)); E0->build(); if (two) E0->set_layouts({lc}); else E0->set_layouts({lc, lu}); E0->set_refs(refs.rows);
  if (two) { std::thread b1([&] { E1.reset(new Engine(ck, g1)); E1->build(); E1->set_layouts({lu}); E1->set_refs(refs.rows); }); b1.join(); CHECK(hipSetDevice(g0)); }
  printf("engine%s ready %.1f s (%.2f GB resident each), GPU %d%s\n", two ? "s" : "", (now_ms() - tb) / 1000, E0->resident_bytes / 1e9, g0, two ? (" + GPU " + std::to_string(g1)).c_str() : ""); fflush(stdout); }
  VF x = unipc::noise(NX, seed); const VF noise = x; const std::vector<double> sch = unipc::schedule(steps);
  auto denoise = [&](const VF& xs, double sigma) { VF vc, ac, vu, au; const float ts = (float)sigma * 1000.0f;   // -> guided x0 prediction
    if (four) E4->forward_pair(xs.data(), xs.data() + nvid, cond.data(), neg.data(), ts, vc, ac, vu, au);   // both guidance forwards interleaved on the four cards
    else if (two) { std::thread t1([&] { CHECK(hipSetDevice(g1)); E1->forward(xs.data(), xs.data() + nvid, neg.data(), ts, vu, au); }); CHECK(hipSetDevice(g0)); E0->forward(xs.data(), xs.data() + nvid, cond.data(), ts, vc, ac); t1.join(); }
    else { E0->use(0); E0->forward(xs.data(), xs.data() + nvid, cond.data(), ts, vc, ac); E0->use(1); E0->forward(xs.data(), xs.data() + nvid, neg.data(), ts, vu, au); }
    return unipc::guided_x0(xs, sigma, vc, ac, vu, au, s_v, s_a); };
  mref::StOut out; VF traj_audio, traj_x; const double t_all = now_ms(); double ts0 = t_all;
  unipc::run(x, steps, denoise, [&](int i, const VF& xb, const VF& den) { traj_audio.insert(traj_audio.end(), den.begin() + nvid, den.end()); if (NX * (long)steps < 50000000L) traj_x.insert(traj_x.end(), xb.begin(), xb.end());
    printf("step %3d/%d sigma %.5f  %.1f s\n", i + 1, steps, sch[i], (now_ms() - ts0) / 1000); fflush(stdout); ts0 = now_ms(); return true; });
  const double tsamp = (now_ms() - t_all) / 1000;
  VF vfin(x.begin(), x.begin() + nvid), afin(x.begin() + nvid, x.end()), vn(noise.begin(), noise.begin() + nvid), an(noise.begin() + nvid, noise.end());
  out.add("video", {1, 48, Tl, lc.Hh, lc.Ww}, vfin); out.add("audio", {1, 64, La}, afin); out.add("noise.video", {1, 48, Tl, lc.Hh, lc.Ww}, vn); out.add("noise.audio", {1, 64, La}, an);
  out.add("traj.audio_x0", {steps, 64, La}, traj_audio); if (!traj_x.empty()) out.add("traj.x_t", {steps, NX}, traj_x);
  out.meta = {{"mode", four ? "gpu-engine4 (TP4) w8a8 group-scales int8-attention" : "gpu-engine1 w8a8 group-scales int8-attention"}, {"seed", argv[9]}, {"steps", argv[8]}, {"width", argv[5]}, {"height", argv[6]}, {"seconds", argv[7]}, {"cond", argv[2]}, {"neg", argv[3]}, {"cfg_video", std::to_string(s_v)}, {"cfg_audio", std::to_string(s_a)}, {"refs", argc > 13 ? argv[13] : "-"}};
  out.save(argv[4]); printf("saved %s  sampling %.1f s (%.2f s per step), total %.1f min\n", argv[4], tsamp, tsamp / steps, (now_ms() - tb) / 60000); return 0; }
