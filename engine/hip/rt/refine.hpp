// MAGI-2 refiner stage: a finished preview (540p) video latent -> the 1080p latent with twice the latent frames.
// As SandAI's evaluate_magi2_refiner_with_latent and the fork's Magi2RefinerLatent + Magi2RefinerModelSampling:
//   1. trilinear upsampling (align_corners) of the normalised latent [48][T][H][W] to [48][2T-1][H2][W2]
//   2. re-noise the variance-preserving way: x = s * latent + sqrt(1 - s^2) * noise, s = sqrt(alpha_bar) of the zero-terminal-SNR
//      DDPM schedule at training step 220 (about 0.84)
//   3. flow-UniPC, 5 steps, shift 5, plain classifier-free guidance 2.0 on the velocity (text only; the refiner has no timestep
//      input and, in the shipping configuration, no audio tokens: the audio of the clip stays the preview's)
// The text features are the preview's (prompt and negative prompt); reference images play no part here.
#pragma once
#include "refiner.hpp"
#include "sampler.hpp"
namespace rf {
constexpr int REFINE_STEPS = 5, RENOISE_INDEX = 220; constexpr float REFINE_CFG = 2.0f; constexpr double REFINE_SHIFT = 5.0;
// sqrt(alpha_bar) at a training step: betas = linspace(sqrt(0.00085), sqrt(0.012), 1000)^2, rescaled so that the last step has zero signal
inline double renoise_scale(int index = RENOISE_INDEX) { const int n = 1000; std::vector<double> s(n); const double b0 = std::sqrt(0.00085), b1 = std::sqrt(0.0120); double ac = 1.0;
  for (int i = 0; i < n; ++i) { const double b = b0 + (b1 - b0) * i / (n - 1); ac *= 1.0 - b * b; s[i] = (double)std::sqrt((float)ac); }
  const double first = s[0], last = s[n - 1]; return (double)(float)((float)(s[index] - last) * (float)(first / (first - last))); }
// v [48][T][H][W] -> [48][To][Ho][Wo], trilinear with aligned corners (torch.nn.functional.interpolate semantics)
inline VF upsample(const VF& v, long T, long H, long W, long To, long Ho, long Wo) { VF o((size_t)48 * To * Ho * Wo);
  auto axis = [](long n, long m, std::vector<int>& i0, std::vector<float>& f) { i0.resize(m); f.resize(m); const float sc = m > 1 ? (float)(n - 1) / (float)(m - 1) : 0.0f;
    for (long j = 0; j < m; ++j) { const float p = sc * (float)j; long a = (long)p; if (a > n - 1) a = n - 1; i0[j] = (int)a; f[j] = p - (float)a; } };
  std::vector<int> it, ih, iw; std::vector<float> ft, fh, fw; axis(T, To, it, ft); axis(H, Ho, ih, fh); axis(W, Wo, iw, fw);
  par_for(48 * To, [&](long ct) { const long c = ct / To, t = ct % To; const long t0 = it[t], t1 = std::min(T - 1, t0 + 1); const float a = ft[t]; const float* s0 = &v[(size_t)(c * T + t0) * H * W]; const float* s1 = &v[(size_t)(c * T + t1) * H * W]; float* d = &o[(size_t)(c * To + t) * Ho * Wo];
    for (long h = 0; h < Ho; ++h) { const long h0 = ih[h], h1 = std::min(H - 1, h0 + 1); const float b = fh[h];
      for (long w = 0; w < Wo; ++w) { const long w0 = iw[w], w1 = std::min(W - 1, w0 + 1); const float g = fw[w];
        auto at = [&](const float* s, long hh) { return s[hh * W + w0] * (1.0f - g) + s[hh * W + w1] * g; };
        const float p0 = at(s0, h0) * (1.0f - b) + at(s0, h1) * b, p1 = at(s1, h0) * (1.0f - b) + at(s1, h1) * b; d[h * Wo + w] = p0 * (1.0f - a) + p1 * a; } } });
  return o; }
struct RefineOut { VF latent; long T, H, W; double seconds; };
// lat: preview video latent [48][T][H][W]; width / height of the refined clip in pixels (multiples of 16); cond / neg: text
// features [Lt][5120]. on_step(i, steps, seconds of the step) returns false to stop (the result is then empty).
// The refiner must be built; its work buffers are allocated here and freed before returning.
template <class OnStep> RefineOut refine(Refiner& E, const VF& lat, long T, long H, long W, long width, long height, const float* cond, long lt_c, const float* neg, long lt_u, int steps, float cfg, uint64_t seed, OnStep on_step) {
  RefineOut R; R.T = 2 * T - 1; R.H = height / 16; R.W = width / 16; const double t0 = now_ms(); const bool guided = cfg != 1.0f;
  VF x = upsample(lat, T, H, W, R.T, R.H, R.W); const double s = renoise_scale(); const float fs = (float)s, fn = (float)std::sqrt(1.0 - s * s);
  { const VF nz = m2::unipc::noise((long)x.size(), seed); par_for((long)x.size() / 4096 + 1, [&](long b) { const size_t e = std::min(x.size(), (size_t)(b + 1) * 4096); for (size_t i = (size_t)b * 4096; i < e; ++i) x[i] = x[i] * fs + nz[i] * fn; }); }
  E.set_shape(R.T, R.H, R.W, guided ? std::vector<long>{lt_c, lt_u} : std::vector<long>{lt_c}); E.set_text(0, cond); if (guided) E.set_text(1, neg);
  double ts = now_ms(); int done = 0;
  const bool ok = m2::unipc::run(x, steps, [&](const VF& xs, double sigma) { VF vc, vu; E.forward(0, xs.data(), vc); if (guided) E.forward(1, xs.data(), vu); VF d(xs.size());
      par_for((long)xs.size() / 4096 + 1, [&](long b) { const size_t e = std::min(xs.size(), (size_t)(b + 1) * 4096); for (size_t i = (size_t)b * 4096; i < e; ++i) { const float v = guided ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i]; d[i] = xs[i] - (float)sigma * v; } });
      return d; },
    [&](int i, const VF&, const VF&) { const double tn = now_ms(); const bool go = on_step(i, steps, (tn - ts) / 1e3); ts = tn; done = i + 1; return go; }, REFINE_SHIFT);
  E.clear_shape(); if (ok) R.latent = std::move(x); R.seconds = (now_ms() - t0) / 1e3; return R; }
}  // namespace rf
