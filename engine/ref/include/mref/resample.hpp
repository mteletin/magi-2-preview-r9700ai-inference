// Fourier-method resampling, as scipy.signal.resample does it for a real signal (the MAGI-2 pipeline's audio time stretch):
// take the DFT, keep the bins up to the new Nyquist frequency (the unpaired bin doubled when shortening, halved when lengthening),
// and transform back at the new length, scaled so that amplitudes are preserved.
// The DFT is a plain mixed-radix transform for any length in double precision (the lengths here are L * 2048 in and L * 1764 out,
// L = number of audio latents, so their prime factors are small or come from L itself).
#pragma once
#include <cmath>
#include <complex>
#include <vector>
namespace mref::rs {
typedef std::complex<double> cd;
struct Plan { long N; std::vector<cd> w;   // w[j] = e^(sign * 2 pi i j / N)
  Plan(long n, int sign) : N(n), w(n) { const double a = sign * 2.0 * M_PI / (double)n; for (long j = 0; j < n; ++j) w[j] = cd(std::cos(a * (double)j), std::sin(a * (double)j)); }
  static long smallest_factor(long n) { for (long p = 2; p * p <= n; ++p) if (n % p == 0) return p; return n; }
  // out[k] = sum_j in[j * stride] w_n^(j k), n values
  void rec(const cd* in, cd* out, long n, long stride, std::vector<cd>& tmp) const { if (n == 1) { out[0] = in[0]; return; } const long p = smallest_factor(n), m = n / p, ws = N / n;
    for (long r = 0; r < p; ++r) rec(in + r * stride, out + r * m, m, stride * p, tmp);
    if (p == 2) { for (long k = 0; k < m; ++k) { const cd a = out[k], b = out[m + k] * w[k * ws]; out[k] = a + b; out[m + k] = a - b; } return; }
    cd* y = tmp.data();   // callers give tmp at least p entries; sub-transforms are finished, so one buffer serves all levels
    for (long k = 0; k < m; ++k) { for (long r = 0; r < p; ++r) y[r] = out[r * m + k];
      for (long q = 0; q < p; ++q) { const long step = (k + q * m) % n; long idx = 0; cd acc = y[0]; for (long r = 1; r < p; ++r) { idx += step; if (idx >= n) idx -= n; acc += y[r] * w[idx * ws]; } out[q * m + k] = acc; } } }
  void run(const cd* in, cd* out) const { long mx = 2; for (long n = N; n > 1;) { const long p = smallest_factor(n); mx = std::max(mx, p); n /= p; } std::vector<cd> tmp(mx); rec(in, out, N, 1, tmp); } };
// x[n] (stride sx) -> y[num] (stride sy)
inline void resample(const float* x, long n, long sx, float* y, long num, long sy) { const long m = std::min(num, n), h = m / 2; std::vector<cd> a(n), X(n), Y(num, cd(0, 0)), o(num);
  for (long i = 0; i < n; ++i) a[i] = cd(x[i * sx], 0.0);
  Plan(n, -1).run(a.data(), X.data());
  Y[0] = X[0]; for (long j = 1; j <= (m - 1) / 2; ++j) { Y[j] = X[j]; Y[num - j] = std::conj(X[j]); }
  if (m % 2 == 0 && m > 0) { if (num < n) Y[h] = cd(2.0 * X[h].real(), 0.0); else if (num > n) { Y[h] = 0.5 * X[h]; Y[num - h] = std::conj(Y[h]); } else Y[h] = cd(X[h].real(), 0.0); }
  Plan(num, +1).run(Y.data(), o.data()); const double sc = 1.0 / (double)n; for (long i = 0; i < num; ++i) y[i * sy] = (float)(o[i].real() * sc); }
// MAGI-2: wave [n][channels] in the 51.2 kHz layout -> [n * 441 / 512][channels] for 44.1 kHz playback
inline std::vector<float> stretch_441_512(const float* wave, long n, int channels, long& num) { num = (long)((double)n * (441.0 / 512.0)); std::vector<float> o((size_t)num * channels);
#pragma omp parallel for schedule(static)
  for (int c = 0; c < channels; ++c) resample(wave + c, n, channels, o.data() + c, num, channels);
  return o; }
}  // namespace mref::rs
