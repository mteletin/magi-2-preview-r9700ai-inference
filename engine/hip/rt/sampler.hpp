// MAGI-2 sampling loop: flow-UniPC (bh2, order 2) on the flow_unipc schedule (shift 7; 5 for the refiner), host arithmetic in fp32/double exactly as
// ref/tools/magi2_sample.cpp (verified against the fork, C055). Shared by the command-line sampler and the server.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
namespace m2 { namespace unipc {
inline double lam(double s) { return std::log(1 - s) - std::log(s); }
struct Coef { double h_phi_1, b_h; std::vector<double> rks, b; };
inline Coef coef(const std::vector<double>& sch, int step, double st, double s0, int order, int hoff) {
  Coef c; const double l0 = lam(s0), h = lam(st) - l0; for (int k = 1; k < order; ++k) c.rks.push_back((lam(sch[step - k - hoff]) - l0) / h); c.rks.push_back(1.0);
  const double hh = -h; c.h_phi_1 = std::expm1(hh); double hpk = c.h_phi_1 / hh - 1; c.b_h = std::expm1(hh); double fact = 1;
  for (int k = 1; k <= order; ++k) { c.b.push_back(hpk * fact / c.b_h); fact *= k + 1; hpk = hpk / hh - 1 / fact; } return c; }
// shift: 7 for the preview model, 5 for the refiner
inline std::vector<double> schedule(int steps, double shift = 7.0) { std::vector<double> sch(steps + 1); const double st0 = (double)(float)0.999, dlt = (0.0 - st0) / steps;
  for (int i = 0; i < steps; ++i) { double s = st0 + i * dlt; sch[i] = (double)(float)(shift * s / (1 + (shift - 1.0) * s)); } sch[steps] = 0.0; return sch; }
// start noise for a latent of n values (video then audio), as the command-line sampler has always drawn it
inline std::vector<float> noise(long n, uint64_t seed) { std::mt19937_64 rg(seed); std::normal_distribution<float> nd(0, 1); std::vector<float> x(n); for (auto& v : x) v = nd(rg); return x; }
// x: start noise in, final latent out. den(x, sigma) -> guided x0 prediction (same length as x).
// on_step(i, x_before_update, x0_prediction) is called once per step after the model ran; returning false stops the run.
// Returns false if it was stopped.
template <class Den, class OnStep> bool run(std::vector<float>& x, int steps, Den den_fn, OnStep on_step, double shift = 7.0) {
  const long NX = (long)x.size(); const std::vector<double> sch = schedule(steps, shift); std::vector<std::vector<float>> outs; std::vector<float> last; bool have_last = false; int this_order = 1, lower = 0; const int order = 2;
  for (int i = 0; i < steps; ++i) { const std::vector<float> den = den_fn(x, sch[i]);
    if (!on_step(i, x, den)) return false;
    if (have_last) { const double st = sch[i], s0 = sch[i - 1]; Coef c = coef(sch, i, st, s0, this_order, 1);
      std::vector<double> rhos; if (this_order == 1) rhos = {0.5}; else { const double r10 = c.rks[0], det = 1 - r10; rhos = {(c.b[0] - c.b[1]) / det, (c.b[1] - r10 * c.b[0]) / det}; }
      const auto& m0 = outs.back();
      for (long j = 0; j < NX; ++j) { double corr = 0; if (this_order == 2) corr = rhos[0] * ((outs[outs.size() - 2][j] - m0[j]) / c.rks[0]);
        x[j] = (float)(st / s0 * last[j] - (1 - st) * c.h_phi_1 * m0[j] - (1 - st) * c.b_h * (corr + rhos.back() * (den[j] - m0[j]))); } }
    outs.push_back(den); if ((int)outs.size() > order) outs.erase(outs.begin());
    this_order = std::min({order, steps - i, lower + 1}); last = x; have_last = true;
    { const double st = sch[i + 1], s0 = sch[i]; Coef c = coef(sch, i, st, s0, this_order, 0); const auto& m0 = outs.back();
      for (long j = 0; j < NX; ++j) { double pred = 0; if (this_order == 2) pred = 0.5 * ((outs[0][j] - m0[j]) / c.rks[0]);
        x[j] = (float)(st / s0 * x[j] - (1 - st) * c.h_phi_1 * m0[j] - (1 - st) * c.b_h * pred); } }
    lower = std::min(lower + 1, order); }
  return true; }
// dual classifier-free guidance on the two forwards -> x0 prediction: video scale s_v on the first nvid values, audio scale s_a on the rest
inline std::vector<float> guided_x0(const std::vector<float>& xs, double sigma, const std::vector<float>& vc, const std::vector<float>& ac, const std::vector<float>& vu, const std::vector<float>& au, float s_v, float s_a) {
  const long nvid = (long)vc.size(), naud = (long)ac.size(); std::vector<float> d(nvid + naud);
  for (long i = 0; i < nvid; ++i) { const float v = vu[i] + s_v * (vc[i] - vu[i]); d[i] = xs[i] - (float)sigma * v; }
  for (long i = 0; i < naud; ++i) { const float v = au[i] + s_a * (ac[i] - au[i]); d[nvid + i] = xs[nvid + i] - (float)sigma * v; } return d; }
}}  // namespace m2::unipc
