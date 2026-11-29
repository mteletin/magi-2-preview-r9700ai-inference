// MAGI-2 audio decode on the CPU (decoder + time stretch).
//   adec_validate check <stable-audio-open-1.0.safetensors> <oracle_dump.safetensors>
//       the dump of oracle/oracle_audio_decode.py: sine accuracy, our weight normalisation against torch's effective weights, every
//       top-level layer against the fork's fp32 CPU run, the wave against the CPU and the production (GPU) runs, the resampler
//       alone and the whole chain against scipy / the production output
//   adec_validate decode <stable-audio-open-1.0.safetensors> <latents.safetensors> <out.wav | out.f32>
//       44.1 kHz stereo, clamped to [-1, 1]: 16-bit WAV, or raw float32 [samples][2] when the name ends in .f32 (for the muxer)
#include <cstdio>
#include <random>
#include "mref/audio_vae.hpp"
#include "mref/resample.hpp"
#include "mref/quant.hpp"
using namespace mref; using namespace mref::avae;
static std::vector<float> get(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); if (t.dtype != "F32") throw std::runtime_error("not F32: " + n); std::vector<float> v(t.numel()); memcpy(v.data(), t.data, t.bytes); return v; }
static Err cmp_seq(const Seq& s, const std::vector<float>& ref) { if ((long)ref.size() != s.T * s.C) return Err{-1, -1, 0}; std::vector<float> a((size_t)s.T * s.C), r(a.size());   // ours [T][C], oracle [1][C][T]
  for (long t = 0; t < s.T; ++t) for (long c = 0; c < s.C; ++c) { a[t * s.C + c] = s.row(t)[c]; r[t * s.C + c] = ref[(size_t)c * s.T + t]; } return compare(a.data(), r.data(), (long)a.size()); }
static void write_wav(const char* path, const std::vector<float>& w, long n, int ch, int sr) { FILE* f = fopen(path, "wb"); if (!f) { perror(path); exit(1); } const uint32_t bytes = (uint32_t)(n * ch * 2); auto u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); }; auto u16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
  fwrite("RIFF", 1, 4, f); u32(36 + bytes); fwrite("WAVEfmt ", 1, 8, f); u32(16); u16(1); u16((uint16_t)ch); u32((uint32_t)sr); u32((uint32_t)(sr * ch * 2)); u16((uint16_t)(ch * 2)); u16(16); fwrite("data", 1, 4, f); u32(bytes);
  std::vector<int16_t> pcm((size_t)n * ch); for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = (int16_t)(std::min(1.0f, std::max(-1.0f, w[i])) * 32767.0f); fwrite(pcm.data(), 2, pcm.size(), f); fclose(f); }
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see the header of tools/adec_validate.cpp\n"); return 1; }
  const std::string mode = argv[1]; Checkpoint ck{std::string(argv[2])}; double t0 = omp_get_wtime(); Decoder M(ck); printf("decoder loaded in %.1f s\n", omp_get_wtime() - t0);
  if (mode == "check") { SafetensorsFile D(argv[3]); bool ok = true;
    { std::mt19937 rg(1); std::uniform_real_distribution<float> ud(-3000.0f, 3000.0f); double mx = 0; for (int i = 0; i < 2000000; ++i) { float x[4]; for (auto& v : x) v = i < 1000000 ? ud(rg) : ud(rg) * 0.003f; float s[4]; _mm_storeu_ps(s, sin4(_mm_loadu_ps(x))); for (int k = 0; k < 4; ++k) mx = std::max(mx, std::fabs((double)s[k] - std::sin((double)x[k]))); }
      printf("sine: max error against the library's double sine over 8,000,000 arguments in +-3000: %.3e\n", mx); ok = ok && mx < 1e-7; }
    { magi2::Weights W(ck); const char* names[4][2] = {{"w.layer0", "layers.0"}, {"w.b1.up", "layers.1.layers.1"}, {"w.b1.res0.conv7", "layers.1.layers.2.layers.1"}, {"w.layer7", "layers.7"}};
      for (auto& nm : names) { const auto ours = eff_weight(W, std::string("pretransform.model.decoder.") + nm[1]), ref = get(D, nm[0]); const Err e = ours.size() == ref.size() ? compare(ours.data(), ref.data(), (long)ref.size()) : Err{-1, -1, 0}; printf("weight normalisation %-28s rel %.3e\n", nm[1], e.rel); ok = ok && e.rel >= 0 && e.rel < 1e-5; } }
    auto& lt = D.tensors.at("in.latent"); const long L = lt.shape[2]; const auto lat = get(D, "in.latent"); double worst = 0;
    M.tap = [&](const std::string& name, const Seq& s) { const std::string key = "c." + name; if (!D.tensors.count(key)) return; const Err e = cmp_seq(s, get(D, key)); worst = std::max(worst, e.rel); printf("  %-10s [%ld x %ld] rel %.3e\n", name.c_str(), s.T, s.C, e.rel); fflush(stdout); };
    t0 = omp_get_wtime(); const Seq wav = M.decode(lat.data(), L); const double td = omp_get_wtime() - t0; std::vector<float> w51((size_t)wav.T * 2); memcpy(w51.data(), wav.row(0), w51.size() * 4);
    const auto c51 = get(D, "c.wave51"), g51 = get(D, "g.wave51"), c44 = get(D, "c.wave44"), g44 = get(D, "g.wave44"); const Err e1 = compare(w51.data(), c51.data(), (long)c51.size()), e2 = compare(w51.data(), g51.data(), (long)g51.size());
    printf("decoder: %ld latents -> %ld samples x 2 in %.2f s (with the layer checks; convolutions %.2f s, Snake %.2f s); worst layer rel %.3e; wave vs the fork's CPU fp32 run: rel %.3e (max abs %.2e); vs the production GPU run: rel %.3e\n", L, wav.T, td, M.t_conv, M.t_snake, worst, e1.rel, e1.maxabs, e2.rel); ok = ok && e1.rel < 1e-4;
    { M.tap = nullptr; double best = 1e9, bc = 0, bs = 0; for (int i = 0; i < 3; ++i) { t0 = omp_get_wtime(); const Seq w2 = M.decode(lat.data(), L); const double t = omp_get_wtime() - t0; if (t < best) { best = t; bc = M.t_conv; bs = M.t_snake; } } printf("decoder alone, best of 3: %.2f s (convolutions %.2f s, Snake %.2f s)\n", best, bc, bs); }
    long num = 0; t0 = omp_get_wtime(); const auto r_ref = rs::stretch_441_512(c51.data(), wav.T, 2, num); const Err e3 = compare(r_ref.data(), c44.data(), (long)c44.size());
    printf("resampler alone (the fork's wave in, scipy's result as reference): %ld -> %ld samples, rel %.3e (max abs %.2e), %.2f s\n", wav.T, num, e3.rel, e3.maxabs, omp_get_wtime() - t0); ok = ok && e3.rel < 1e-4;
    const auto w44 = rs::stretch_441_512(w51.data(), wav.T, 2, num); const Err e4 = compare(w44.data(), g44.data(), (long)g44.size()); double ss = 0, pk = 0; for (float v : w44) { ss += (double)v * v; pk = std::max(pk, (double)std::fabs(v)); }
    printf("whole chain vs the production output (44.1 kHz): rel %.3e (max abs %.2e) = %.1f dB below the signal; our wave rms %.4f peak %.3f\n", e4.rel, e4.maxabs, -20 * std::log10(std::max(e4.rel, 1e-30)), std::sqrt(ss / w44.size()), pk); ok = ok && e4.rel < 1e-4;
    printf("%s\n", ok ? "OK" : "MISMATCH"); return ok ? 0 : 2; }
  if (mode == "decode" && argc >= 5) { SafetensorsFile Lf(argv[3]); auto& at = Lf.tensors.at("audio"); const long L = at.shape[2]; t0 = omp_get_wtime(); const Seq wav = M.decode((const float*)at.data, L); const double t1 = omp_get_wtime(); long num = 0; const auto w44 = rs::stretch_441_512(wav.row(0), wav.T, 2, num);
    const std::string out = argv[4]; if (out.size() > 4 && out.substr(out.size() - 4) == ".f32") { std::vector<float> c(w44); for (auto& v : c) v = std::min(1.0f, std::max(-1.0f, v)); FILE* f = fopen(argv[4], "wb"); if (!f) { perror(argv[4]); return 1; } fwrite(c.data(), 4, c.size(), f); fclose(f); } else write_wav(argv[4], w44, num, 2, 44100);
    printf("%ld latents -> %.2f s of stereo audio: decoder %.2f s, resampling %.2f s -> %s\n", L, num / 44100.0, t1 - t0, omp_get_wtime() - t1, argv[4]); return 0; }
  fprintf(stderr, "bad arguments\n"); return 1; }
