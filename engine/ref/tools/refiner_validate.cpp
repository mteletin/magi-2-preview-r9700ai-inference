// MAGI-2 refiner, CPU reference.
//   refiner_validate check <refiner.safetensors> <oracle_dump.safetensors>
//       forward on the oracle's inputs; compares the pre-adapter output, every layer's attention branch and residual, and the output
//   refiner_validate dump <refiner.safetensors> <out.safetensors> <T> <H> <W> <Lt> [seed=1] [stage_layer=-1]
//       seeded random input at a latent shape; writes in.video, in.context, pre.out, layerNN.out, out.video (+ every stage of one layer)
#include <chrono>
#include <cstdio>
#include <random>
#include "mref/refiner.hpp"
using namespace mref; using namespace mref::refiner;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); if (t.dtype != "F32") throw std::runtime_error("not F32: " + n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see the header of tools/refiner_validate.cpp\n"); return 1; }
  const std::string mode = argv[1]; Checkpoint ck{std::string(argv[2])}; Model M(ck); printf("refiner: %d layers, config %s\n", LAYERS, ck.meta.count("config") ? ck.meta["config"].c_str() : "-");
  if (mode == "check") { SafetensorsFile D(argv[3]); auto& vt = D.tensors.at("in.video"); auto& ct = D.tensors.at("in.context"); const Layout lay{vt.shape[2], vt.shape[3], vt.shape[4], ct.shape[1]}; const long N = lay.tokens();
    const Blocks B(lay.T, lay.H, lay.W); printf("latent %ldx%ldx%ld, %ld video + %ld text tokens, block grid %ldx%ldx%ld\n", lay.T, lay.H, lay.W, lay.video(), lay.Lt, B.nb[0], B.nb[1], B.nb[2]);
    const auto video = get(D, "in.video"), ctx = get(D, "in.context"); double worst = 0; const double t0 = omp_get_wtime();
    const auto out = M.forward(lay, video.data(), ctx.data(), [&](int li, const std::vector<float>& h, const std::vector<float>& ao) { char nm[32];
      if (li < 0) { const Err e = compare(h.data(), get(D, "pre.out").data(), N * HID); printf("pre-adapter            rel %.3e\n", e.rel); worst = std::max(worst, e.rel); return; }
      snprintf(nm, sizeof nm, "layer%02d.attn", li); const Err ea = compare(ao.data(), get(D, nm).data(), N * HID); snprintf(nm, sizeof nm, "layer%02d.out", li); const auto ref = get(D, nm);
      const Err e = compare(h.data(), ref.data(), N * HID), ev = compare(h.data(), ref.data(), lay.video() * HID), et = compare(h.data() + lay.video() * HID, ref.data() + lay.video() * HID, lay.Lt * HID);
      printf("layer %2d  attention branch rel %.3e   residual rel %.3e (video %.3e, text %.3e)\n", li, ea.rel, e.rel, ev.rel, et.rel); fflush(stdout); worst = std::max({worst, ea.rel, e.rel}); });
    const Err eo = compare(out.data(), get(D, "out.video").data(), (long)out.size()); worst = std::max(worst, eo.rel);
    printf("output (video velocity) rel %.3e  cos %.9f   forward %.1f s (linears %.1f, attention %.1f)\nworst rel %.3e -> %s\n", eo.rel, eo.cos, omp_get_wtime() - t0, M.t_lin, M.t_attn, worst, worst < 1e-3 ? "OK" : "MISMATCH");
    return worst < 1e-3 ? 0 : 2; }
  if (mode == "dump" && argc >= 8) { const Layout lay{atol(argv[4]), atol(argv[5]), atol(argv[6]), atol(argv[7])}; const uint64_t seed = argc > 8 ? strtoull(argv[8], nullptr, 10) : 1; const int sl = argc > 9 ? atoi(argv[9]) : -1;
    std::mt19937_64 rg(seed); std::normal_distribution<float> nd(0, 1); std::vector<float> video(48 * lay.video()), ctx(lay.Lt * 5120); for (auto& v : video) v = nd(rg); for (auto& v : ctx) v = 0.5f * nd(rg);
    StOut so; so.add("in.video", {1, 48, lay.T, lay.H, lay.W}, video); so.add("in.context", {1, lay.Lt, 5120}, ctx); g_ld = &so; g_ld_layer = sl; const double t0 = omp_get_wtime();
    const auto out = M.forward(lay, video.data(), ctx.data(), [&](int li, const std::vector<float>& h, const std::vector<float>&) { char nm[32]; if (li < 0) snprintf(nm, sizeof nm, "pre.out"); else snprintf(nm, sizeof nm, "layer%02d.out", li); so.add(nm, {lay.tokens(), HID}, h);
      if (li >= 0 && li % 5 == 4) { printf("layer %d done, %.0f s\n", li, omp_get_wtime() - t0); fflush(stdout); } });
    so.add("out.video", {1, 48, lay.T, lay.H, lay.W}, out); so.save(argv[3]); printf("%ld tokens, forward %.1f s (linears %.1f, attention %.1f) -> %s\n", lay.tokens(), omp_get_wtime() - t0, M.t_lin, M.t_attn, argv[3]); return 0; }
  fprintf(stderr, "bad arguments\n"); return 1; }
