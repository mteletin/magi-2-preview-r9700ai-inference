// JPEG -> 8-bit RGB. No library; arithmetic chosen to reproduce libjpeg-turbo's default decoder exactly (what Pillow runs), so a
// reference image yields the same pixels as on the PyTorch / Pillow path.
// Sources (local copies in docs-cache): ITU-T T.81; libjpeg-turbo 3.1.4.1 jidctint.c (accurate integer inverse DCT, 13-bit
// constants, two passes), jdsample.c ("fancy" triangle upsampling of 2:1 chroma, replication otherwise), jdcolor.c (YCbCr -> RGB
// with 16-bit fixed-point tables), jdmainct.c (context rows: the first / last real sample row is repeated), jdapimin.c (how the
// colour space is guessed), jdmaster.c (range-limit table); Pillow 12.2.0 JpegImagePlugin.py, JpegDecode.c, Convert.c (CMYK).
// Supported: baseline, extended-sequential and progressive Huffman JPEG, 8 bits per sample; 1 component (grey), 3 (YCbCr, or RGB
// when the file says so) or 4 (CMYK / YCCK with Adobe's inverted convention, converted like Pillow's convert("RGB")); any
// sampling factors with integer ratios; restart intervals; several scans. Refused with a message: arithmetic coding, lossless and
// hierarchical JPEG, 12-bit samples, truncated data.
// Also returned: the EXIF orientation when present (APP1 Exif, else an XMP packet), which the caller applies.
#pragma once
#include <omp.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "image.hpp"
#include "png.hpp"   // tiff_orientation, xmp_orientation, kMaxPixels
namespace mref::img {
namespace jpgd {
static const uint8_t kZig[64 + 16] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
                                      63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63};   // positions past 63 (corrupt run lengths) land on the last coefficient, as in libjpeg
struct Huff { bool ok = false; uint8_t bits[17] = {0}, val[256] = {0}; int maxcode[18], valptr[17], mincode[17]; uint16_t fast[512];   // fast: (length << 8) | symbol for codes up to 9 bits
  void build() { int code = 0, k = 0; memset(fast, 0, sizeof fast);
    for (int l = 1; l <= 16; ++l) { valptr[l] = k; mincode[l] = code; for (int i = 0; i < bits[l]; ++i, ++k, ++code) { if (code >= (1 << l) || k >= 256) throw std::runtime_error("JPEG: bad Huffman table"); if (l <= 9) for (int f = code << (9 - l); f < ((code + 1) << (9 - l)); ++f) fast[f] = (uint16_t)((l << 8) | val[k]); } maxcode[l] = bits[l] ? code - 1 : -1; if (code > (1 << l)) throw std::runtime_error("JPEG: bad Huffman table"); code <<= 1; }
    maxcode[17] = 0x7FFFFFFF; ok = true; } };
// entropy-coded bytes: MSB first, FF 00 is a data byte FF, any other marker ends the segment and zeros are supplied after it
// (as libjpeg does). Running off the end of the file counts as a marker; `starved()` then tells whether decoding needed bits
// that were not there (a truncated file) or only missed the end-of-image marker.
struct Bits { const uint8_t* p; size_t n, pos; uint64_t buf = 0; int cnt = 0; bool hit = false, eof = false; long pad = 0;
  Bits(const uint8_t* p_, size_t n_, size_t pos_) : p(p_), n(n_), pos(pos_) {}
  inline void fill() { while (cnt <= 56) { uint8_t b = 0; if (!hit) { if (pos >= n || (p[pos] == 0xFF && pos + 1 >= n)) { hit = eof = true; } else { b = p[pos]; if (b == 0xFF) { if (p[pos + 1] == 0) pos += 2; else hit = true; } else ++pos; } }
      if (hit) { b = 0; pad += 8; } buf = (buf << 8) | b; cnt += 8; } }
  inline uint32_t peek(int k) { if (cnt < k) fill(); return (uint32_t)((buf >> (cnt - k)) & ((1u << k) - 1)); }
  inline void drop(int k) { cnt -= k; }
  inline int get(int k) { if (k == 0) return 0; const uint32_t v = peek(k); cnt -= k; return (int)v; }
  inline int bit() { return get(1); }
  bool starved() const { return eof && pad > cnt; } };
}  // namespace jpgd
inline Image decode_jpeg(const uint8_t* p, size_t n, int* orientation = nullptr) { using namespace jpgd;
  if (n < 4 || p[0] != 0xFF || p[1] != 0xD8) throw std::runtime_error("not a JPEG file");
  struct Comp { int id = 0, h = 1, v = 1, tq = 0, td = 0, ta = 0; int bw = 0, bh = 0;   // bw x bh: blocks stored (padded to whole MCUs)
    int nbw = 0, nbh = 0, dw = 0, dh = 0;   // blocks and samples that are really in the image
    std::vector<int16_t> coef; uint16_t q[64]; bool have_q = false; std::vector<uint8_t> plane; };
  Comp C[4]; int nc = 0, W = 0, H = 0, hmax = 1, vmax = 1, mcux = 0, mcuy = 0, restart = 0, adobe = -1, xorient = 0; bool jfif = false, progressive = false, have_sof = false, done = false, any_scan = false;
  uint16_t Q[4][64]; bool haveQ[4] = {false, false, false, false}; Huff hdc[4], hac[4]; std::vector<uint8_t> exif; size_t pos = 2;
  auto need = [&](size_t k) { if (pos + k > n) throw std::runtime_error("JPEG: file ends early"); };
  while (!done) { if (any_scan && pos + 2 > n) break;   // no end-of-image marker after the last scan: accepted, as libjpeg does
    need(2); if (p[pos] != 0xFF) { ++pos; continue; } while (pos < n && p[pos] == 0xFF) ++pos; if (any_scan && pos >= n) break; need(1); const int m = p[pos++]; if (m == 0 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue; if (m == 0xD8) continue;
    if (m == 0xD9) { done = true; break; }
    need(2); const size_t len = ((size_t)p[pos] << 8) | p[pos + 1]; if (len < 2) throw std::runtime_error("JPEG: bad segment length"); need(len); const uint8_t* d = p + pos + 2; const size_t dl = len - 2; pos += len;
    if (m == 0xE0) { if (dl >= 14 && !memcmp(d, "JFIF\0", 5)) jfif = true; }
    else if (m == 0xE1) { if (dl >= 6 && !memcmp(d, "Exif\0\0", 6)) { if (exif.empty()) exif.assign(d + 6, d + dl); else exif.insert(exif.end(), d + 6, d + dl); }
      else if (dl > 29 && !memcmp(d, "http://ns.adobe.com/xap/1.0/\0", 29)) xorient = xmp_orientation((const char*)d + 29, dl - 29); }
    else if (m == 0xEE) { if (dl >= 12 && !memcmp(d, "Adobe", 5)) adobe = d[11]; }
    else if (m == 0xDB) { size_t i = 0; while (i < dl) { const int pq = d[i] >> 4, tq = d[i] & 15; ++i; if (tq > 3 || pq > 1 || i + (pq ? 128 : 64) > dl) throw std::runtime_error("JPEG: bad quantisation table"); for (int k = 0; k < 64; ++k) { Q[tq][kZig[k]] = pq ? (uint16_t)((d[i] << 8) | d[i + 1]) : d[i]; i += pq ? 2 : 1; } haveQ[tq] = true; } }
    else if (m == 0xC4) { size_t i = 0; while (i < dl) { if (i + 17 > dl) throw std::runtime_error("JPEG: bad Huffman table"); const int tc = d[i] >> 4, th = d[i] & 15; if (tc > 1 || th > 3) throw std::runtime_error("JPEG: bad Huffman table"); Huff& h = tc ? hac[th] : hdc[th]; int cnt = 0; h.bits[0] = 0; for (int l = 1; l <= 16; ++l) { h.bits[l] = d[i + l]; cnt += h.bits[l]; }
        i += 17; if (cnt > 256 || i + cnt > dl) throw std::runtime_error("JPEG: bad Huffman table"); memset(h.val, 0, sizeof h.val); memcpy(h.val, d + i, cnt); i += cnt; h.build(); } }
    else if (m == 0xDD) { if (dl < 2) throw std::runtime_error("JPEG: bad restart interval"); restart = (d[0] << 8) | d[1]; }
    else if (m == 0xC0 || m == 0xC1 || m == 0xC2) { if (have_sof) throw std::runtime_error("JPEG: more than one frame"); if (dl < 6) throw std::runtime_error("JPEG: bad frame header"); progressive = m == 0xC2; if (d[0] != 8) throw std::runtime_error("JPEG: " + std::to_string((int)d[0]) + "-bit samples are not supported (8-bit only)");
      H = (d[1] << 8) | d[2]; W = (d[3] << 8) | d[4]; nc = d[5]; if (H == 0 || W == 0 || (long)W * H > kMaxPixels) throw std::runtime_error("JPEG: image dimensions " + std::to_string(W) + "x" + std::to_string(H) + " are not accepted"); if ((nc != 1 && nc != 3 && nc != 4) || dl < 6 + (size_t)nc * 3) throw std::runtime_error("JPEG: " + std::to_string(nc) + " components are not supported");
      for (int i = 0; i < nc; ++i) { C[i].id = d[6 + 3 * i]; C[i].h = d[7 + 3 * i] >> 4; C[i].v = d[7 + 3 * i] & 15; C[i].tq = d[8 + 3 * i]; if (C[i].h < 1 || C[i].h > 4 || C[i].v < 1 || C[i].v > 4 || C[i].tq > 3) throw std::runtime_error("JPEG: bad component description"); hmax = std::max(hmax, C[i].h); vmax = std::max(vmax, C[i].v); }
      mcux = (W + 8 * hmax - 1) / (8 * hmax); mcuy = (H + 8 * vmax - 1) / (8 * vmax);
      for (int i = 0; i < nc; ++i) { Comp& c = C[i]; if (hmax % c.h || vmax % c.v) throw std::runtime_error("JPEG: fractional sampling ratios are not supported"); c.bw = mcux * c.h; c.bh = mcuy * c.v; c.dw = (W * c.h + hmax - 1) / hmax; c.dh = (H * c.v + vmax - 1) / vmax; c.nbw = (c.dw + 7) / 8; c.nbh = (c.dh + 7) / 8; c.coef.assign((size_t)c.bw * c.bh * 64, 0); }
      have_sof = true; }
    else if (m == 0xC3 || (m >= 0xC5 && m <= 0xCF && m != 0xC8 && m != 0xCC)) throw std::runtime_error(m >= 0xC9 ? "JPEG: arithmetic coding is not supported" : m == 0xC3 ? "JPEG: lossless JPEG is not supported" : "JPEG: hierarchical JPEG is not supported");
    else if (m == 0xDA) { if (!have_sof) throw std::runtime_error("JPEG: scan before the frame header"); if (dl < 1) throw std::runtime_error("JPEG: bad scan header"); const int ns = d[0]; if (ns < 1 || ns > 4 || dl < (size_t)(4 + 2 * ns)) throw std::runtime_error("JPEG: bad scan header");
      Comp* sc[4]; for (int i = 0; i < ns; ++i) { sc[i] = nullptr; for (int k = 0; k < nc; ++k) if (C[k].id == d[1 + 2 * i]) { sc[i] = &C[k]; break; } if (!sc[i]) throw std::runtime_error("JPEG: scan names an unknown component"); sc[i]->td = d[2 + 2 * i] >> 4; sc[i]->ta = d[2 + 2 * i] & 15; if (sc[i]->td > 3 || sc[i]->ta > 3) throw std::runtime_error("JPEG: bad table selector");
        if (!sc[i]->have_q) { if (!haveQ[sc[i]->tq]) throw std::runtime_error("JPEG: quantisation table missing"); memcpy(sc[i]->q, Q[sc[i]->tq], sizeof sc[i]->q); sc[i]->have_q = true; } }   // a component keeps the table in force at its first scan
      int Ss = d[1 + 2 * ns], Se = d[2 + 2 * ns]; const int Ah = d[3 + 2 * ns] >> 4, Al = d[3 + 2 * ns] & 15; if (!progressive) { Ss = 0; Se = 63; }
      if (progressive && (Ss > Se || Se > 63 || (Ss == 0 && Se != 0) || (Ss > 0 && ns != 1) || Al > 13)) throw std::runtime_error("JPEG: bad progressive scan parameters");
      const bool dc_scan = Ss == 0, refine = progressive && Ah != 0; for (int i = 0; i < ns; ++i) { if ((!progressive || (dc_scan && !refine)) && !hdc[sc[i]->td].ok) throw std::runtime_error("JPEG: Huffman table missing"); if ((!progressive || !dc_scan) && !hac[sc[i]->ta].ok) throw std::runtime_error("JPEG: Huffman table missing"); }
      Bits b(p, n, pos); int pred[4] = {0, 0, 0, 0}; int eobrun = 0; const long nm = ns == 1 ? (long)sc[0]->nbw * sc[0]->nbh : (long)mcux * mcuy; long left = restart;
      auto dec = [&](const Huff& h) -> int { const uint32_t look = b.peek(16); const uint16_t f = h.fast[look >> 7]; if (f) { b.drop(f >> 8); return f & 255; } int l = 10; int code = (int)(look >> 6); while (code > h.maxcode[l]) { ++l; if (l > 16) throw std::runtime_error("JPEG: bad Huffman code"); code = (int)(look >> (16 - l)); } b.drop(l); return h.val[h.valptr[l] + code - h.mincode[l]]; };
      auto ext = [&](int s) -> int { if (s == 0) return 0; const int v = b.get(s); return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v; };
      auto block = [&](Comp& c, int16_t* blk, int ci) {
        if (!progressive) { const int s = dec(hdc[c.td]); if (s > 15) throw std::runtime_error("JPEG: bad DC value"); pred[ci] += ext(s); blk[0] = (int16_t)pred[ci]; const Huff& h = hac[c.ta];
          for (int k = 1; k < 64; ++k) { const int rs = dec(h), r = rs >> 4, s2 = rs & 15; if (s2) { k += r; blk[kZig[k]] = (int16_t)ext(s2); } else { if (r != 15) break; k += 15; } } }
        else if (dc_scan) { if (!refine) { const int s = dec(hdc[c.td]); if (s > 15) throw std::runtime_error("JPEG: bad DC value"); pred[ci] += ext(s); blk[0] = (int16_t)(pred[ci] * (1 << Al)); } else if (b.bit()) blk[0] |= (int16_t)(1 << Al); }
        else if (!refine) { if (eobrun > 0) { --eobrun; return; } const Huff& h = hac[c.ta];
          for (int k = Ss; k <= Se; ++k) { const int rs = dec(h), r = rs >> 4, s = rs & 15; if (s) { k += r; blk[kZig[k]] = (int16_t)(ext(s) * (1 << Al)); } else { if (r == 15) k += 15; else { eobrun = 1 << r; if (r) eobrun += b.get(r); --eobrun; break; } } } }
        else { const int p1 = 1 << Al, m1 = -(1 << Al); int k = Ss; const Huff& h = hac[c.ta];
          if (eobrun == 0) { for (; k <= Se; ++k) { const int rs = dec(h); int r = rs >> 4, s = rs & 15; if (s) s = b.bit() ? p1 : m1; else if (r != 15) { eobrun = 1 << r; if (r) eobrun += b.get(r); break; }
              do { int16_t* cf = blk + kZig[k]; if (*cf != 0) { if (b.bit()) { if ((*cf & p1) == 0) *cf = (int16_t)(*cf + (*cf >= 0 ? p1 : m1)); } } else { if (--r < 0) break; } ++k; } while (k <= Se);
              if (s) blk[kZig[k]] = (int16_t)s; } }
          if (eobrun > 0) { for (; k <= Se; ++k) { int16_t* cf = blk + kZig[k]; if (*cf != 0 && b.bit()) { if ((*cf & p1) == 0) *cf = (int16_t)(*cf + (*cf >= 0 ? p1 : m1)); } } --eobrun; } } };
      for (long mi = 0; mi < nm; ++mi) {
        if (restart && left == 0) {   // restart interval: the data is byte-aligned and RSTn follows; predictors and the end-of-band run start over
          if (b.starved()) throw std::runtime_error("JPEG: data ends inside a scan (truncated file)");
          size_t q = b.pos; while (q + 1 < n && !(p[q] == 0xFF && p[q + 1] != 0 && p[q + 1] != 0xFF)) ++q;   // the next marker (normally right here)
          if (q + 1 >= n || p[q + 1] < 0xD0 || p[q + 1] > 0xD7) throw std::runtime_error("JPEG: restart marker missing");
          b = Bits(p, n, q + 2); memset(pred, 0, sizeof pred); eobrun = 0; left = restart; }
        if (ns == 1) { Comp& c = *sc[0]; const long by = mi / c.nbw, bx = mi % c.nbw; block(c, c.coef.data() + ((size_t)by * c.bw + bx) * 64, 0); }
        else { const long my = mi / mcux, mx = mi % mcux; for (int i = 0; i < ns; ++i) { Comp& c = *sc[i]; for (int v = 0; v < c.v; ++v) for (int hh = 0; hh < c.h; ++hh) block(c, c.coef.data() + ((size_t)(my * c.v + v) * c.bw + mx * c.h + hh) * 64, i); } }
        if (restart) --left; }
      if (b.starved()) throw std::runtime_error("JPEG: data ends inside a scan (truncated file)");
      { size_t q = b.pos; while (q + 1 < n && !(p[q] == 0xFF && p[q + 1] != 0 && p[q + 1] != 0xFF && !(p[q + 1] >= 0xD0 && p[q + 1] <= 0xD7))) ++q; pos = q + 1 < n ? q : n; }   // continue at the marker after the scan's data
      any_scan = true; }
  }
  if (!have_sof || !any_scan) throw std::runtime_error("JPEG: no image data"); for (int i = 0; i < nc; ++i) if (!C[i].have_q) throw std::runtime_error("JPEG: a component has no scan");
  // ---- inverse DCT (jidctint.c), per component into a plane of bw * 8 x bh * 8 samples
  auto limit = [](long x) -> uint8_t { const int v = (int)(x & 1023); return (uint8_t)(v < 128 ? v + 128 : v < 512 ? 255 : v < 896 ? 0 : v - 896); };
  for (int i = 0; i < nc; ++i) { Comp& c = C[i]; c.plane.resize((size_t)c.bw * 8 * c.bh * 8); const size_t stride = (size_t)c.bw * 8;
#pragma omp parallel for schedule(static)
    for (int by = 0; by < c.bh; ++by) for (int bx = 0; bx < c.bw; ++bx) { const int16_t* in = c.coef.data() + ((size_t)by * c.bw + bx) * 64; long ws[64]; uint8_t* out = c.plane.data() + (size_t)by * 8 * stride + (size_t)bx * 8;
        constexpr long F0_298 = 2446, F0_390 = 3196, F0_541 = 4433, F0_765 = 6270, F0_899 = 7373, F1_175 = 9633, F1_501 = 12299, F1_847 = 15137, F1_961 = 16069, F2_053 = 16819, F2_562 = 20995, F3_072 = 25172;
        for (int x = 0; x < 8; ++x) { auto dq = [&](int r) -> long { return (long)in[r * 8 + x] * (long)c.q[r * 8 + x]; };
          long z2 = dq(2), z3 = dq(6), z1 = (z2 + z3) * F0_541, t2 = z1 + z3 * -F1_847, t3 = z1 + z2 * F0_765; z2 = dq(0); z3 = dq(4); long t0 = (z2 + z3) * 8192, t1 = (z2 - z3) * 8192; const long t10 = t0 + t3, t13 = t0 - t3, t11 = t1 + t2, t12 = t1 - t2;
          t0 = dq(7); t1 = dq(5); t2 = dq(3); t3 = dq(1); z1 = t0 + t3; z2 = t1 + t2; z3 = t0 + t2; long z4 = t1 + t3; const long z5 = (z3 + z4) * F1_175; t0 *= F0_298; t1 *= F2_053; t2 *= F3_072; t3 *= F1_501; z1 *= -F0_899; z2 *= -F2_562; z3 *= -F1_961; z4 *= -F0_390; z3 += z5; z4 += z5; t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;
          auto ds = [](long v) -> long { return (v + 1024) >> 11; }; ws[0 * 8 + x] = ds(t10 + t3); ws[7 * 8 + x] = ds(t10 - t3); ws[1 * 8 + x] = ds(t11 + t2); ws[6 * 8 + x] = ds(t11 - t2); ws[2 * 8 + x] = ds(t12 + t1); ws[5 * 8 + x] = ds(t12 - t1); ws[3 * 8 + x] = ds(t13 + t0); ws[4 * 8 + x] = ds(t13 - t0); }
        for (int y = 0; y < 8; ++y) { const long* w = ws + y * 8; uint8_t* o = out + (size_t)y * stride;
          long z2 = w[2], z3 = w[6], z1 = (z2 + z3) * F0_541, t2 = z1 + z3 * -F1_847, t3 = z1 + z2 * F0_765; long t0 = (w[0] + w[4]) * 8192, t1 = (w[0] - w[4]) * 8192; const long t10 = t0 + t3, t13 = t0 - t3, t11 = t1 + t2, t12 = t1 - t2;
          t0 = w[7]; t1 = w[5]; t2 = w[3]; t3 = w[1]; z1 = t0 + t3; z2 = t1 + t2; z3 = t0 + t2; long z4 = t1 + t3; const long z5 = (z3 + z4) * F1_175; t0 *= F0_298; t1 *= F2_053; t2 *= F3_072; t3 *= F1_501; z1 *= -F0_899; z2 *= -F2_562; z3 *= -F1_961; z4 *= -F0_390; z3 += z5; z4 += z5; t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;
          auto ds = [](long v) -> long { return (v + 131072) >> 18; }; o[0] = limit(ds(t10 + t3)); o[7] = limit(ds(t10 - t3)); o[1] = limit(ds(t11 + t2)); o[6] = limit(ds(t11 - t2)); o[2] = limit(ds(t12 + t1)); o[5] = limit(ds(t12 - t1)); o[3] = limit(ds(t13 + t0)); o[4] = limit(ds(t13 - t0)); } }
    c.coef = std::vector<int16_t>(); }
  // ---- upsampling to W x H (jdsample.c) and colour conversion (jdcolor.c), row by row
  int cs = 0;   // 0 grey, 1 YCbCr, 2 RGB, 3 CMYK, 4 YCCK
  if (nc == 3) { if (jfif) cs = 1; else if (adobe >= 0) cs = adobe == 0 ? 2 : 1; else cs = (C[0].id == 'R' && C[1].id == 'G' && C[2].id == 'B') ? 2 : 1; } else if (nc == 4) cs = adobe == 2 || (adobe >= 0 && adobe != 0) ? 4 : 3;
  int crr[256], cbb[256]; long crg[256], cbg[256]; for (int i = 0; i < 256; ++i) { const long x = i - 128; crr[i] = (int)((91881L * x + 32768) >> 16); cbb[i] = (int)((116130L * x + 32768) >> 16); crg[i] = -46802L * x; cbg[i] = -22554L * x + 32768; }
  auto clamp8 = [](int v) -> uint8_t { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); };
  Image im(W, H);
#pragma omp parallel
  { std::vector<uint8_t> line[4]; for (int i = 0; i < nc; ++i) line[i].resize((size_t)2 * C[i].bw * 8 * 4 + 16);
#pragma omp for schedule(static)
    for (int y = 0; y < H; ++y) { const uint8_t* src[4];
      for (int i = 0; i < nc; ++i) { const Comp& c = C[i]; const int hs = hmax / c.h, vs = vmax / c.v; const size_t stride = (size_t)c.bw * 8; auto rowp = [&](int r) { return c.plane.data() + (size_t)std::min(std::max(r, 0), c.dh - 1) * stride; }; uint8_t* o = line[i].data(); const int nw = c.dw;
        if (hs == 1 && vs == 1) { src[i] = rowp(y); continue; }
        if (hs == 2 && vs == 1 && nw > 2) { const uint8_t* s = rowp(y); o[0] = s[0]; o[1] = (uint8_t)((s[0] * 3 + s[1] + 2) >> 2); for (int x = 1; x < nw - 1; ++x) { const int v = s[x] * 3; o[2 * x] = (uint8_t)((v + s[x - 1] + 1) >> 2); o[2 * x + 1] = (uint8_t)((v + s[x + 1] + 2) >> 2); } o[2 * nw - 2] = (uint8_t)((s[nw - 1] * 3 + s[nw - 2] + 1) >> 2); o[2 * nw - 1] = s[nw - 1]; }
        else if (hs == 1 && vs == 2) { const int r = y >> 1; const uint8_t *s0 = rowp(r), *s1 = rowp((y & 1) ? r + 1 : r - 1); const int bias = (y & 1) ? 2 : 1; for (int x = 0; x < nw; ++x) o[x] = (uint8_t)((s0[x] * 3 + s1[x] + bias) >> 2); }
        else if (hs == 2 && vs == 2 && nw > 2) { const int r = y >> 1; const uint8_t *s0 = rowp(r), *s1 = rowp((y & 1) ? r + 1 : r - 1); int last, cur = s0[0] * 3 + s1[0], next = s0[1] * 3 + s1[1]; o[0] = (uint8_t)((cur * 4 + 8) >> 4); o[1] = (uint8_t)((cur * 3 + next + 7) >> 4); last = cur; cur = next;
          for (int x = 1; x < nw - 1; ++x) { next = s0[x + 1] * 3 + s1[x + 1]; o[2 * x] = (uint8_t)((cur * 3 + last + 8) >> 4); o[2 * x + 1] = (uint8_t)((cur * 3 + next + 7) >> 4); last = cur; cur = next; } o[2 * nw - 2] = (uint8_t)((cur * 3 + last + 8) >> 4); o[2 * nw - 1] = (uint8_t)((cur * 4 + 7) >> 4); }
        else { const uint8_t* s = rowp(y / vs); for (int x = 0; x < nw; ++x) for (int k = 0; k < hs; ++k) o[x * hs + k] = s[x]; }   // replication (also 2:1 when the component is at most 2 samples wide)
        src[i] = o; }
      uint8_t* o = im.row(y);
      if (cs == 0) for (int x = 0; x < W; ++x) o[3 * x] = o[3 * x + 1] = o[3 * x + 2] = src[0][x];
      else if (cs == 1) for (int x = 0; x < W; ++x) { const int yy = src[0][x], cb = src[1][x], cr = src[2][x]; o[3 * x] = clamp8(yy + crr[cr]); o[3 * x + 1] = clamp8(yy + (int)((cbg[cb] + crg[cr]) >> 16)); o[3 * x + 2] = clamp8(yy + cbb[cb]); }
      else if (cs == 2) for (int x = 0; x < W; ++x) { o[3 * x] = src[0][x]; o[3 * x + 1] = src[1][x]; o[3 * x + 2] = src[2][x]; }
      else for (int x = 0; x < W; ++x) { int c0 = src[0][x], c1 = src[1][x], c2 = src[2][x]; const int k = src[3][x];
          if (cs == 4) { const int yy = c0, cb = c1, cr = c2; c0 = clamp8(255 - (yy + crr[cr])); c1 = clamp8(255 - (yy + (int)((cbg[cb] + crg[cr]) >> 16))); c2 = clamp8(255 - (yy + cbb[cb])); }
          // Pillow reads the four channels inverted ("CMYK;I"), then converts: ink = 255 - channel, nk = 255 - K', out = nk - ink * nk / 255 (rounded)
          const int nk = k; auto mul = [](int a, int bb) { const int t = a * bb + 128; return ((t >> 8) + t) >> 8; }; o[3 * x] = clamp8(nk - mul(255 - c0, nk)); o[3 * x + 1] = clamp8(nk - mul(255 - c1, nk)); o[3 * x + 2] = clamp8(nk - mul(255 - c2, nk)); } } }
  if (orientation) { const int e = exif.empty() ? 0 : tiff_orientation(exif.data(), exif.size()); *orientation = e ? e : xorient; } return im; }
}  // namespace mref::img
