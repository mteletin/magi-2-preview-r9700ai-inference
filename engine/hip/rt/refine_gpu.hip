// MAGI-2 refiner from the command line: a finished preview latent (540p) -> the refined latent (1080p, twice the latent frames).
// usage: refine_gpu <refiner.safetensors> <preview_latents.safetensors> <cond.safetensors> <neg.safetensors> <out.safetensors>
//                   [width=1920] [height=1088] [steps=5] [cfg=2.0] [seed=42] [gpus=0,1,2,3]
// The output keeps the preview's audio latent, so the usual decode step turns it into the final clip (video at 25 fps).
#include "refine.hpp"
using namespace rf;
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: refine_gpu <refiner.safetensors> <preview_latents.safetensors> <cond.safetensors> <neg.safetensors> <out.safetensors> [width=1920] [height=1088] [steps=5] [cfg=2.0] [seed=42] [gpus=0,1,2,3]\n"); return 1; }
  const long width = argc > 6 ? atol(argv[6]) : 1920, height = argc > 7 ? atol(argv[7]) : 1088; const int steps = argc > 8 ? atoi(argv[8]) : REFINE_STEPS; const float cfg = argc > 9 ? (float)atof(argv[9]) : REFINE_CFG; const uint64_t seed = argc > 10 ? strtoull(argv[10], nullptr, 10) : 42;
  std::vector<int> devs; for (const char* p = argc > 11 ? argv[11] : "0,1,2,3"; *p;) { devs.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
  mref::Checkpoint ck{std::string(argv[1])}; mref::SafetensorsFile Lf(argv[2]), C(argv[3]), Ng(argv[4]);
  auto getf = [](mref::SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); VF v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; };
  auto& vt = Lf.tensors.at("video"); const long T = vt.shape[2], H = vt.shape[3], W = vt.shape[4]; const VF lat = getf(Lf, "video"), cond = getf(C, "cond"), neg = getf(Ng, "cond"); const long lc = C.tensors.at("cond").shape[1], lu = Ng.tensors.at("cond").shape[1];
  printf("refiner: preview latent %ldx%ldx%ld -> %ldx%ld px = latent %ldx%ldx%ld (%ld video tokens); text cond %ld / neg %ld; steps %d cfg %.1f seed %lu; re-noise signal scale %.7f\n", T, H, W, width, height, 2 * T - 1, height / 16, width / 16, (2 * T - 1) * (height / 16) * (width / 16), lc, lu, steps, cfg, (unsigned long)seed, renoise_scale()); fflush(stdout);
  const double tb = now_ms(); Refiner E(ck, devs); E.build(); printf("refiner ready %.1f s (%.2f GB resident per card), %d card(s)\n", (now_ms() - tb) / 1e3, E.cards[0]->resident / 1e9, E.R()); fflush(stdout);
  const RefineOut R = refine(E, lat, T, H, W, width, height, cond.data(), lc, neg.data(), lu, steps, cfg, seed + 1, [&](int i, int n, double s) { printf("refiner step %d/%d  %.1f s\n", i + 1, n, s); fflush(stdout); return true; });
  mref::StOut out; out.add("video", {1, 48, R.T, R.H, R.W}, R.latent); if (Lf.tensors.count("audio")) { auto& at = Lf.tensors.at("audio"); out.add("audio", std::vector<long>(at.shape.begin(), at.shape.end()), getf(Lf, "audio")); }
  out.meta = {{"mode", "gpu-refiner w8a8 group-scales int8-window-attention"}, {"preview", argv[2]}, {"cond", argv[3]}, {"neg", argv[4]}, {"width", std::to_string(width)}, {"height", std::to_string(height)}, {"steps", std::to_string(steps)}, {"cfg", std::to_string(cfg)}, {"seed", std::to_string(seed)}, {"fps", "25"}};
  out.save(argv[5]); printf("saved %s  refiner %.1f s (%.1f s per step), total %.1f s\n", argv[5], R.seconds, R.seconds / steps, (now_ms() - tb) / 1e3); return 0; }
