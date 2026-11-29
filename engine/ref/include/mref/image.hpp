// 8-bit RGB images: Pillow's Lanczos resize, bit for bit, and the fork's preparation of a MAGI-2 reference image.
// Sources: Pillow 12.2.0 src/libImaging/Resample.c (precompute_coeffs, normalize_coeffs_8bpc, ImagingResampleHorizontal_8bpc /
// Vertical_8bpc, ImagingResampleInner) and src/PIL/Image.py (resize); the fork's comfy_extras/nodes/nodes_magi2.py reference_pixels
// @ b7e50fb. Local copies: docs-cache/pillow-12.2.0-*. Test vectors: oracle/oracle_ref_pixels.py, checked by tools/refenc_validate.
//   - two passes, horizontal then vertical; each pass rounds to 8 bits; a pass whose size does not change is skipped
//   - coefficients: Lanczos (a = 3) stretched by max(1, in / out), evaluated in double at the pixel centres, normalised to sum 1,
//     then rounded to 22-bit fixed point (half away from zero); sums start at half an output level and are clamped to [0, 255]
#pragma once
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace mref::img {
struct Image { int w = 0, h = 0; std::vector<uint8_t> px;   // [h][w][3], R G B
  Image() {} Image(int w_, int h_, uint8_t fill = 0) : w(w_), h(h_), px((size_t)w_ * h_ * 3, fill) {}
  uint8_t* row(int y) { return px.data() + (size_t)y * w * 3; } const uint8_t* row(int y) const { return px.data() + (size_t)y * w * 3; } };
namespace detail {
constexpr int PREC = 22;
struct Coeffs { int ksize = 0; std::vector<int> lo, n; std::vector<int32_t> k; };   // output i reads inputs [lo[i], lo[i] + n[i]) with k[i * ksize + j]
inline double sinc(double x) { if (x == 0.0) return 1.0; x = x * M_PI; return std::sin(x) / x; }
inline double lanczos(double x) { return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3) : 0.0; }
inline Coeffs coeffs(int in, int out) { Coeffs c; const double scale = (double)in / out, fs = scale < 1.0 ? 1.0 : scale, support = 3.0 * fs, ss = 1.0 / fs;
  c.ksize = (int)std::ceil(support) * 2 + 1; c.lo.resize(out); c.n.resize(out); c.k.assign((size_t)out * c.ksize, 0); std::vector<double> kk(c.ksize);
  for (int xx = 0; xx < out; ++xx) { const double center = (xx + 0.5) * scale; double ww = 0.0; int xmin = (int)(center - support + 0.5); if (xmin < 0) xmin = 0; int xmax = (int)(center + support + 0.5); if (xmax > in) xmax = in; xmax -= xmin;
    for (int x = 0; x < xmax; ++x) { const double w = lanczos((x + xmin - center + 0.5) * ss); kk[x] = w; ww += w; }
    for (int x = 0; x < xmax; ++x) { if (ww != 0.0) kk[x] /= ww; c.k[(size_t)xx * c.ksize + x] = kk[x] < 0 ? (int32_t)(-0.5 + kk[x] * (1 << PREC)) : (int32_t)(0.5 + kk[x] * (1 << PREC)); }
    c.lo[xx] = xmin; c.n[xx] = xmax; }
  return c; }
inline uint8_t clip8(int32_t v) { v >>= PREC; return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }
}  // namespace detail
// Image.resize((w, h), Image.Resampling.LANCZOS) of an RGB image
inline Image resize_lanczos(const Image& in, int w, int h) { using namespace detail;
  if (w < 1 || h < 1) throw std::runtime_error("resize: height and width must be > 0"); if (in.w < 1 || in.h < 1) throw std::runtime_error("resize: empty image");
  if (w == in.w && h == in.h) return in;
  const Image* src = &in; Image tmp;
  if (w != in.w) { const Coeffs c = coeffs(in.w, w); tmp = Image(w, in.h);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < in.h; ++y) { const uint8_t* s = in.row(y); uint8_t* d = tmp.row(y);
      for (int xx = 0; xx < w; ++xx) { const int32_t* k = c.k.data() + (size_t)xx * c.ksize; const uint8_t* p = s + (size_t)c.lo[xx] * 3; int32_t s0 = 1 << (PREC - 1), s1 = s0, s2 = s0;
        for (int x = 0; x < c.n[xx]; ++x) { s0 += p[3 * x] * k[x]; s1 += p[3 * x + 1] * k[x]; s2 += p[3 * x + 2] * k[x]; }
        d[3 * xx] = clip8(s0); d[3 * xx + 1] = clip8(s1); d[3 * xx + 2] = clip8(s2); } }
    src = &tmp; }
  if (h == src->h) return tmp;
  const Coeffs c = coeffs(src->h, h); Image out(src->w, h); const int rw = src->w * 3;
#pragma omp parallel
  { std::vector<int32_t> acc(rw);
#pragma omp for schedule(static)
    for (int yy = 0; yy < h; ++yy) { const int32_t* k = c.k.data() + (size_t)yy * c.ksize; std::fill(acc.begin(), acc.end(), 1 << (PREC - 1));
      for (int y = 0; y < c.n[yy]; ++y) { const uint8_t* s = src->row(c.lo[yy] + y); const int32_t kv = k[y]; for (int x = 0; x < rw; ++x) acc[x] += s[x] * kv; }
      uint8_t* d = out.row(yy); for (int x = 0; x < rw; ++x) d[x] = clip8(acc[x]); } }
  return out; }
// Sizes of the fork's reference_pixels for an iw x ih image and a clip of width x height: the letterbox canvas (tw, th), the
// fitted image (fw, fh) and the result (ow, oh). false when the result would be empty (the fork raises there).
struct RefSize { int tw, th, fw, fh, ow, oh; };
inline bool reference_size(int iw, int ih, int width, int height, RefSize& r) { if (iw < 1 || ih < 1) return false; const int length = std::max(width, height);
  if (iw > ih) { r.tw = length; r.th = (int)((double)((long)ih * length) / (double)iw); } else { r.tw = (int)((double)((long)iw * length) / (double)ih); r.th = length; }
  if (r.tw < 32 || r.th < 32) return false;
  const double scale = std::min((double)r.tw / iw, (double)r.th / ih);
  r.fw = std::max(1, (int)std::nearbyint(iw * scale)); r.fh = std::max(1, (int)std::nearbyint(ih * scale));   // Python's round(): half to even
  r.ow = r.tw - r.tw % 32; r.oh = r.th - r.th % 32; return r.fw <= r.tw && r.fh <= r.th; }
// The fork's reference_pixels: fit the image inside a canvas whose long edge is max(width, height) and whose aspect is the image's
// (white background), then floor both sides to multiples of 32; both resizes with Lanczos.
inline Image reference_pixels(const Image& in, int width, int height) { RefSize r; if (!reference_size(in.w, in.h, width, height, r)) throw std::runtime_error("reference image " + std::to_string(in.w) + "x" + std::to_string(in.h) + " is too elongated for a " + std::to_string(std::max(width, height)) + "-pixel long edge");
  const Image fit = resize_lanczos(in, r.fw, r.fh); Image canvas(r.tw, r.th, 255); const int ox = (r.tw - r.fw) / 2, oy = (r.th - r.fh) / 2;
  for (int y = 0; y < r.fh; ++y) memcpy(canvas.row(oy + y) + (size_t)ox * 3, fit.row(y), (size_t)r.fw * 3);
  return resize_lanczos(canvas, r.ow, r.oh); }
}  // namespace mref::img
