// MAGI-2 turbo video decoder, CPU reference.
//   vdec_validate check <turbo_vae.safetensors> <oracle_dump.safetensors>
//       the dump of oracle/oracle_turbo_decode.py: decodes its input twice, in fp32 (compared with the fork's fp32 CPU run, f.*) and
//       in the bf16 mode (compared with the fork's production run on a GPU, g.*), stage by stage for every chunk, and the frames
//   vdec_validate decode <turbo_vae.safetensors> <latents.safetensors> <out.rgb> [bf16=1]
//       whole clip on the CPU -> raw RGB24 frames (slow: for small clips)
#include <cstdio>
#include "mref/turbo_vae.hpp"
#include "mref/quant.hpp"
using namespace mref; using namespace mref::tvae;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); if (t.dtype != "F32") throw std::runtime_error("not F32: " + n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
// ours [F][H][W][C] against the oracle's [1][C][F][H][W]
static Err cmp(const Tens& a, const std::vector<float>& ref) { if ((long)ref.size() != (long)a.v.size()) return Err{-1, -1, 0}; const long n = a.vox(); std::vector<float> r(a.v.size());
  for (long c = 0; c < a.C; ++c) for (long i = 0; i < n; ++i) r[i * a.C + c] = ref[(size_t)c * n + i]; return compare(a.v.data(), r.data(), (long)r.size()); }
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see the header of tools/vdec_validate.cpp\n"); return 1; }
  const std::string mode = argv[1]; Checkpoint ck{std::string(argv[2])};
  if (mode == "check") { SafetensorsFile D(argv[3]); auto& zt = D.tensors.at("in.z"); const long F = zt.shape[2], H = zt.shape[3], W = zt.shape[4], n = F * H * W; const auto zr = get(D, "in.z"), lat = get(D, "in.latent");
    Tens z(F, H, W, ZC); for (int c = 0; c < ZC; ++c) for (long i = 0; i < n; ++i) z.v[i * ZC + c] = zr[(size_t)c * n + i];
    const Tens z2 = decoder_input(lat.data(), F, H, W); long dz = 0; for (size_t i = 0; i < z.v.size(); ++i) dz += z.v[i] != z2.v[i]; printf("latent %ldx%ldx%ld; decoder input from the model latent: %ld of %zu values differ from the fork's\n", F, H, W, dz, z.v.size());
    bool ok = dz == 0;
    for (int pass = 0; pass < 2; ++pass) { const bool bf = pass == 1; const char* tag = bf ? "g" : "f"; Decoder M(ck, bf); double worst = 0; const double t0 = omp_get_wtime(); int shown = 0;
      M.tap = [&](int chunk, const std::string& name, const Tens& t) { const std::string key = std::string(tag) + ".c" + std::to_string(chunk) + "." + name; if (!D.tensors.count(key)) return; const Err e = cmp(t, get(D, key)); worst = std::max(worst, e.rel);
        if (chunk == 0 || name == "conv_out") { printf("  %-22s rel %.3e%s", key.c_str(), e.rel, ++shown % 3 == 0 ? "\n" : "   "); fflush(stdout); } };
      const Tens o = M.decode(z); const std::vector<float> ref = get(D, std::string(tag) + ".decoded"), truth = get(D, "f.decoded"); const Err e = cmp(o, ref), et = cmp(o, truth);
      // 8-bit pixels against the same run of the fork
      const long np = o.vox(); long diff = 0, mx = 0; double sum = 0; for (int c = 0; c < 3; ++c) for (long i = 0; i < np; ++i) { const int d = std::abs((int)to_u8(o.v[i * 3 + c]) - (int)to_u8(ref[(size_t)c * np + i])); diff += d != 0; sum += d; mx = std::max<long>(mx, d); }
      printf("\n%s mode: %ld frames %ldx%ld, %.1f s; worst stage rel %.3e; frames vs the fork's %s run: rel %.3e (max abs %.4f); vs fp32 truth: rel %.3e; 8-bit: mean %.4f levels, max %ld, %.2f%% of values differ\n",
             bf ? "bf16" : "fp32", o.F, o.W, o.H, omp_get_wtime() - t0, worst, bf ? "production bf16" : "fp32", e.rel, e.maxabs, et.rel, sum / (3.0 * np), mx, 100.0 * diff / (3.0 * np));
      if (!bf && e.rel > 1e-4) ok = false; if (bf && e.rel > 1e-2) ok = false;
      if (bf) { const auto pix = get(D, "g.pixels"); long bad = 0; for (long i = 0; i < np * 3; ++i) bad += to_u8(ref[(size_t)(i % 3) * np + i / 3]) != (uint8_t)(pix[i] * 255.0f); printf("8-bit conversion rule against the fork's pixel output: %ld mismatches\n", bad); if (bad) ok = false; } }
    printf("%s\n", ok ? "OK" : "MISMATCH"); return ok ? 0 : 2; }
  if (mode == "decode" && argc >= 5) { SafetensorsFile L(argv[3]); auto& vt = L.tensors.at("video"); const long F = vt.shape[2], H = vt.shape[3], W = vt.shape[4]; const bool bf = argc > 5 ? atoi(argv[5]) != 0 : true;
    Decoder M(ck, bf); const double t0 = omp_get_wtime(); const Tens o = M.decode(decoder_input((const float*)vt.data, F, H, W)); std::vector<uint8_t> px(o.v.size()); for (size_t i = 0; i < px.size(); ++i) px[i] = to_u8(o.v[i]);
    FILE* f = fopen(argv[4], "wb"); if (!f) { perror(argv[4]); return 1; } fwrite(px.data(), 1, px.size(), f); fclose(f); printf("%ld frames %ldx%ld RGB24 -> %s (%.1f s)\n", o.F, o.W, o.H, argv[4], omp_get_wtime() - t0); return 0; }
  fprintf(stderr, "bad arguments\n"); return 1; }
