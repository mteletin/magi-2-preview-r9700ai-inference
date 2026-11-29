// PNG -> 8-bit RGB, with our own inflate. No library.
// Formats: every colour type and bit depth of the PNG specification (grey 1/2/4/8/16, RGB 8/16, palette 1/2/4/8, grey+alpha 8/16,
// RGBA 8/16), all five scanline filters, Adam7 interlacing. Conversion to RGB as Pillow's Image.open(...).convert("RGB") does it
// (Pillow 12.2.0 PngImagePlugin.py _MODES, Unpack.c, Convert.c; local copies in docs-cache):
//   - sub-byte grey is scaled to 0..255 (x255, x85, x17), 16-bit samples keep their high byte, alpha is dropped (not blended),
//     palette indices beyond the PLTE chunk are black (measured on Pillow), tRNS / gAMA / colour profiles are ignored
//   - ONE deliberate difference: 16-bit GREY keeps its high byte here; Pillow clips the 16-bit value to 255 (Convert.c I16_RGB),
//     which turns such an image almost white
// Also returned: the EXIF orientation when the file carries one (eXIf chunk, an XMP packet, or ImageMagick's "Raw profile type
// exif" text chunk: the sources Pillow's getexif() looks at).
// Checks: signature, chunk CRCs of the critical chunks, the zlib Adler-32, exact decompressed size.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "image.hpp"
namespace mref::zl {
inline bool g_checksums = true;   // test switch (tools/imgfuzz): without the checksums (Adler-32 here, chunk CRCs in the PNG reader) damaged data reaches the decoders proper
// ---- inflate (RFC 1951) inside a zlib wrapper (RFC 1950)
struct Bits { const uint8_t* p; size_t n, pos = 0; uint64_t buf = 0; int cnt = 0;
  Bits(const uint8_t* p_, size_t n_) : p(p_), n(n_) {}
  inline void fill() { while (cnt <= 56 && pos < n) { buf |= (uint64_t)p[pos++] << cnt; cnt += 8; } }
  inline uint32_t peek(int k) { if (cnt < k) fill(); return (uint32_t)(buf & ((1ull << k) - 1)); }
  inline void drop(int k) { if (cnt < k) throw std::runtime_error("compressed data ends early"); buf >>= k; cnt -= k; }
  inline uint32_t get(int k) { if (k == 0) return 0; const uint32_t v = peek(k); drop(k); return v; }
  void align() { const int r = cnt & 7; buf >>= r; cnt -= r; } };
struct Huff { static constexpr int FAST = 10; uint16_t fast[1 << FAST]; uint16_t count[16], symbol[288];
  void build(const uint8_t* len, int n) { memset(fast, 0, sizeof fast); memset(count, 0, sizeof count); for (int i = 0; i < n; ++i) count[len[i]]++; count[0] = 0;
    int left = 1; for (int l = 1; l < 16; ++l) { left <<= 1; left -= count[l]; if (left < 0) throw std::runtime_error("bad Huffman code in compressed data"); }
    uint16_t offs[16]; offs[1] = 0; for (int l = 1; l < 15; ++l) offs[l + 1] = (uint16_t)(offs[l] + count[l]); for (int i = 0; i < n; ++i) if (len[i]) symbol[offs[len[i]]++] = (uint16_t)i;
    int code = 0, idx = 0; for (int l = 1; l <= FAST; ++l) { for (int k = 0; k < count[l]; ++k, ++code, ++idx) { int rev = 0; for (int b = 0; b < l; ++b) rev |= ((code >> b) & 1) << (l - 1 - b); for (int f = rev; f < (1 << FAST); f += 1 << l) fast[f] = (uint16_t)((l << 12) | symbol[idx]); } code <<= 1; } }
  inline int decode(Bits& b) const { const uint16_t e = fast[b.peek(FAST)]; if (e) { b.drop(e >> 12); return e & 0xFFF; }
    int code = 0, first = 0, index = 0; for (int l = 1; l < 16; ++l) { code |= (int)b.get(1); const int c = count[l]; if (code - c < first) return symbol[index + (code - first)]; index += c; first += c; first <<= 1; code <<= 1; }
    throw std::runtime_error("bad Huffman code in compressed data"); } };
// expect: reserve hint; limit: refuse to produce more than this many bytes (0: no limit)
inline std::vector<uint8_t> inflate_zlib(const uint8_t* p, size_t n, size_t expect = 0, size_t limit = 0) {
  if (n < 6 || (p[0] & 15) != 8 || ((p[0] << 8) | p[1]) % 31 != 0 || (p[1] & 32)) throw std::runtime_error("not a zlib stream");
  static const uint16_t lbase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258}, lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static const uint16_t dbase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577}, dext[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  Bits b(p + 2, n - 2); std::vector<uint8_t> out; out.reserve(expect ? expect : n * 4); Huff hl, hd; bool last = false;
  while (!last) { last = b.get(1); const uint32_t type = b.get(2); if (limit && out.size() > limit) throw std::runtime_error("compressed data is longer than the image needs");
    if (type == 0) { b.align(); const uint32_t len = b.get(16), nlen = b.get(16); if ((len ^ nlen) != 0xFFFF) throw std::runtime_error("bad stored block in compressed data"); for (uint32_t i = 0; i < len; ++i) out.push_back((uint8_t)b.get(8)); continue; }
    if (type == 3) throw std::runtime_error("bad block type in compressed data");
    if (type == 1) { uint8_t l[288]; for (int i = 0; i < 288; ++i) l[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8; hl.build(l, 288); uint8_t d[30]; memset(d, 5, 30); hd.build(d, 30); }
    else { const int nl = (int)b.get(5) + 257, nd = (int)b.get(5) + 1, nc = (int)b.get(4) + 4; static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}; if (nl > 286 || nd > 30) throw std::runtime_error("bad code counts in compressed data");
      uint8_t cl[19] = {0}; for (int i = 0; i < nc; ++i) cl[order[i]] = (uint8_t)b.get(3); Huff hc; hc.build(cl, 19); uint8_t l[320] = {0}; int i = 0;
      while (i < nl + nd) { const int s = hc.decode(b); if (s < 16) { l[i++] = (uint8_t)s; continue; } int rep, val = 0; if (s == 16) { if (i == 0) throw std::runtime_error("bad code lengths in compressed data"); val = l[i - 1]; rep = 3 + (int)b.get(2); } else if (s == 17) rep = 3 + (int)b.get(3); else rep = 11 + (int)b.get(7);
        if (i + rep > nl + nd) throw std::runtime_error("bad code lengths in compressed data"); while (rep--) l[i++] = (uint8_t)val; }
      if (l[256] == 0) throw std::runtime_error("compressed block without an end code"); hl.build(l, nl); hd.build(l + nl, nd); }
    for (;;) { const int s = hl.decode(b); if (s < 256) { out.push_back((uint8_t)s); continue; } if (s == 256) break; if (s > 285) throw std::runtime_error("bad length code in compressed data");
      const size_t len = lbase[s - 257] + b.get(lext[s - 257]); const int ds = hd.decode(b); if (ds > 29) throw std::runtime_error("bad distance code in compressed data"); const size_t dist = dbase[ds] + b.get(dext[ds]); if (dist > out.size()) throw std::runtime_error("bad distance in compressed data");
      const size_t at = out.size(); if (limit && at > limit) throw std::runtime_error("compressed data is longer than the image needs"); out.resize(at + len); uint8_t* d = out.data() + at; const uint8_t* s0 = d - dist; if (dist >= len) memcpy(d, s0, len); else for (size_t i = 0; i < len; ++i) d[i] = s0[i]; } }
  b.align(); uint32_t want = 0; for (int i = 0; i < 4; ++i) want = (want << 8) | b.get(8);
  uint32_t a = 1, s2 = 0; for (size_t i = 0; i < out.size();) { const size_t e = std::min(out.size(), i + 5552); for (; i < e; ++i) { a += out[i]; s2 += a; } a %= 65521; s2 %= 65521; }
  if (g_checksums && ((s2 << 16) | a) != want) throw std::runtime_error("compressed data fails its checksum"); return out; }
}  // namespace mref::zl
namespace mref::img {
constexpr long kMaxPixels = 120000000;   // larger images are refused (Pillow's own limit is 178 megapixels)
inline uint32_t be32(const uint8_t* p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
// EXIF orientation (tag 0x0112 of IFD0) from a TIFF structure; 0 when absent or unreadable
inline int tiff_orientation(const uint8_t* t, size_t n) { if (n < 8) return 0; const bool le = t[0] == 'I' && t[1] == 'I'; if (!le && !(t[0] == 'M' && t[1] == 'M')) return 0;
  auto u16 = [&](size_t o) -> uint32_t { return le ? (uint32_t)(t[o] | (t[o + 1] << 8)) : (uint32_t)((t[o] << 8) | t[o + 1]); }; auto u32 = [&](size_t o) -> uint32_t { return le ? (uint32_t)t[o] | ((uint32_t)t[o + 1] << 8) | ((uint32_t)t[o + 2] << 16) | ((uint32_t)t[o + 3] << 24) : be32(t + o); };
  if (u16(2) != 42) return 0; const size_t ifd = u32(4); if (ifd + 2 > n) return 0; const uint32_t cnt = u16(ifd);
  for (uint32_t i = 0; i < cnt; ++i) { const size_t e = ifd + 2 + (size_t)i * 12; if (e + 12 > n) return 0; if (u16(e) != 0x0112) continue; const uint32_t type = u16(e + 2); const uint32_t v = type == 3 || type == 8 ? u16(e + 8) : type == 4 || type == 9 ? u32(e + 8) : type == 1 || type == 6 ? t[e + 8] : 0; return v <= 8 ? (int)v : 0; }
  return 0; }
// orientation from an XMP packet: the first tiff:Orientation="d" or tiff:Orientation>d (Pillow's pattern)
inline int xmp_orientation(const char* s, size_t n) { static const char key[] = "tiff:Orientation"; const size_t kl = sizeof key - 1;
  for (size_t i = 0; i + kl + 2 < n; ++i) { if (memcmp(s + i, key, kl)) continue; size_t j = i + kl; if (s[j] == '>') j += 1; else if (j + 1 < n && s[j] == '=' && s[j + 1] == '"') j += 2; else continue; if (j < n && s[j] >= '0' && s[j] <= '9') return s[j] - '0'; }
  return 0; }
namespace pngd {
inline uint32_t crc32(const uint8_t* p, size_t n) { static uint32_t T[256]; static bool init = false; if (!init) { for (uint32_t i = 0; i < 256; ++i) { uint32_t c = i; for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; T[i] = c; } init = true; }
  uint32_t c = 0xFFFFFFFFu; for (size_t i = 0; i < n; ++i) c = T[(c ^ p[i]) & 255] ^ (c >> 8); return c ^ 0xFFFFFFFFu; }
inline void unfilter(uint8_t* row, const uint8_t* prev, int type, size_t n, size_t bpp) {   // row: n bytes after the filter byte; prev: the row above, or null
  switch (type) {
    case 0: break;
    case 1: for (size_t i = bpp; i < n; ++i) row[i] = (uint8_t)(row[i] + row[i - bpp]); break;
    case 2: if (prev) for (size_t i = 0; i < n; ++i) row[i] = (uint8_t)(row[i] + prev[i]); break;
    case 3: for (size_t i = 0; i < n; ++i) { const int a = i >= bpp ? row[i - bpp] : 0, b = prev ? prev[i] : 0; row[i] = (uint8_t)(row[i] + ((a + b) >> 1)); } break;
    case 4: for (size_t i = 0; i < n; ++i) { const int a = i >= bpp ? row[i - bpp] : 0, b = prev ? prev[i] : 0, c = (prev && i >= bpp) ? prev[i - bpp] : 0; const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c); row[i] = (uint8_t)(row[i] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)); } break;
    default: throw std::runtime_error("PNG: unknown scanline filter"); } }
}  // namespace pngd
// orientation: EXIF value 1..8, 0 when the file has none
inline Image decode_png(const uint8_t* p, size_t n, int* orientation = nullptr) { using namespace pngd; static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (n < 8 || memcmp(p, sig, 8)) throw std::runtime_error("not a PNG file"); size_t pos = 8; bool have_hdr = false, end = false; uint32_t W = 0, H = 0; int depth = 0, ctype = 0, interlace = 0, orient = 0, xmp_orient = 0;
  std::vector<uint8_t> idat; uint8_t pal[256][3]; memset(pal, 0, sizeof pal); bool have_pal = false;
  while (!end) { if (pos + 12 > n) throw std::runtime_error("PNG: file ends early"); const uint32_t len = be32(p + pos); const uint8_t* ty = p + pos + 4; const uint8_t* d = p + pos + 8; if ((size_t)len > n - pos - 12) throw std::runtime_error("PNG: file ends early");
    const bool critical = !(ty[0] & 32), crc_ok = !zl::g_checksums || crc32(ty, (size_t)len + 4) == be32(d + len); if (!crc_ok && critical) throw std::runtime_error("PNG: a chunk fails its checksum"); pos += 12 + (size_t)len; auto is = [&](const char* t) { return !memcmp(ty, t, 4); };
    if (!have_hdr && !is("IHDR")) throw std::runtime_error("PNG: header chunk missing");
    if (is("IHDR")) { if (len < 13) throw std::runtime_error("PNG: bad header"); W = be32(d); H = be32(d + 4); depth = d[8]; ctype = d[9]; interlace = d[12]; have_hdr = true;
      const bool ok = (ctype == 0 && (depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) || (ctype == 3 && (depth == 1 || depth == 2 || depth == 4 || depth == 8)) || ((ctype == 2 || ctype == 4 || ctype == 6) && (depth == 8 || depth == 16));
      if (!ok || d[10] != 0 || d[11] != 0 || interlace > 1) throw std::runtime_error("PNG: unsupported header values"); if (W == 0 || H == 0 || W > 65535 || H > 65535 || (long)W * H > kMaxPixels) throw std::runtime_error("PNG: image dimensions " + std::to_string(W) + "x" + std::to_string(H) + " are not accepted"); }
    else if (is("PLTE")) { if (len % 3 || len > 768) throw std::runtime_error("PNG: bad palette"); for (uint32_t i = 0; i < len / 3; ++i) memcpy(pal[i], d + 3 * i, 3); have_pal = true; }
    else if (is("IDAT")) idat.insert(idat.end(), d, d + len);
    else if (is("IEND")) end = true;
    else if (critical) throw std::runtime_error("PNG: unknown critical chunk");
    else if (!crc_ok) continue;
    else if (is("eXIf")) { if (!orient) orient = tiff_orientation(d, len); }
    else if (is("iTXt") || is("tEXt") || is("zTXt")) { const uint8_t* z = (const uint8_t*)memchr(d, 0, len); if (!z) continue; const std::string key((const char*)d, z - d); if (key != "XML:com.adobe.xmp" && key != "Raw profile type exif") continue;
      const uint8_t* v = z + 1; const uint8_t* e = d + len; std::string text; bool comp = is("zTXt");
      if (is("iTXt")) { if (e - v < 2) continue; comp = v[0] != 0; v += 2; const uint8_t* z2 = (const uint8_t*)memchr(v, 0, e - v); if (!z2) continue; v = z2 + 1; const uint8_t* z3 = (const uint8_t*)memchr(v, 0, e - v); if (!z3) continue; v = z3 + 1; } else if (comp) { if (e - v < 1) continue; v += 1; }
      try { if (comp) { const auto u = zl::inflate_zlib(v, e - v, 0, 16u << 20); text.assign((const char*)u.data(), u.size()); } else text.assign((const char*)v, e - v); } catch (const std::exception&) { continue; }
      if (key == "XML:com.adobe.xmp") { if (!xmp_orient) xmp_orient = xmp_orientation(text.data(), text.size()); }
      else if (!orient) { size_t at = 0; for (int k = 0; k < 3 && at != std::string::npos; ++k) { at = text.find('\n', at); if (at != std::string::npos) ++at; }   // "\nexif\n    <length>\n<hex>": the hex starts after the third newline
        if (at != std::string::npos) { std::vector<uint8_t> raw; int hi = -1; for (size_t i = at; i < text.size(); ++i) { const char c = text[i]; const int h = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; if (h < 0) continue; if (hi < 0) hi = h; else { raw.push_back((uint8_t)(hi * 16 + h)); hi = -1; } }
          const size_t off = raw.size() > 6 && !memcmp(raw.data(), "Exif\0\0", 6) ? 6 : 0; orient = tiff_orientation(raw.data() + off, raw.size() - off); } } } }
  if (idat.empty()) throw std::runtime_error("PNG: no image data"); if (ctype == 3 && !have_pal) throw std::runtime_error("PNG: palette missing");
  const int ch = ctype == 0 ? 1 : ctype == 2 ? 3 : ctype == 3 ? 1 : ctype == 4 ? 2 : 4; const size_t bpp = std::max(1, ch * depth / 8); auto rowbytes = [&](uint32_t w) { return ((size_t)w * ch * depth + 7) / 8; };
  static const int x0[7] = {0, 4, 0, 2, 0, 1, 0}, y0[7] = {0, 0, 4, 0, 2, 0, 1}, dx[7] = {8, 8, 4, 4, 2, 2, 1}, dy[7] = {8, 8, 8, 4, 4, 2, 2};
  struct Pass { uint32_t w, h; int x0, dx, y0, dy; }; std::vector<Pass> passes; size_t total = 0;
  if (!interlace) passes.push_back({W, H, 0, 1, 0, 1}); else for (int k = 0; k < 7; ++k) { const uint32_t pw = (W + dx[k] - 1 - x0[k]) / dx[k], ph = (H + dy[k] - 1 - y0[k]) / dy[k]; if (pw && ph) passes.push_back({pw, ph, x0[k], dx[k], y0[k], dy[k]}); }
  for (auto& ps : passes) total += (rowbytes(ps.w) + 1) * ps.h;
  std::vector<uint8_t> raw = zl::inflate_zlib(idat.data(), idat.size(), total, total); if (raw.size() != total) throw std::runtime_error("PNG: image data has the wrong length"); idat = std::vector<uint8_t>();
  Image im((int)W, (int)H); size_t at = 0;
  for (auto& ps : passes) { const size_t rb = rowbytes(ps.w); const uint8_t* prev = nullptr;
    for (uint32_t y = 0; y < ps.h; ++y) { uint8_t* row = raw.data() + at + 1; unfilter(row, prev, raw[at], rb, bpp); prev = row; at += rb + 1; uint8_t* o = im.row(ps.y0 + (int)y * ps.dy) + (size_t)ps.x0 * 3; const size_t step = (size_t)ps.dx * 3;
      for (uint32_t x = 0; x < ps.w; ++x, o += step) {
        if (depth < 8) { const int sh = 8 - depth - (int)((x * depth) & 7), v = (row[(x * depth) >> 3] >> sh) & ((1 << depth) - 1); if (ctype == 3) memcpy(o, pal[v], 3); else o[0] = o[1] = o[2] = (uint8_t)(v * (depth == 1 ? 255 : depth == 2 ? 85 : 17)); }
        else { const uint8_t* s = row + (size_t)x * ch * (depth / 8); const int st = depth / 8;   // 16-bit samples are big-endian: the first byte is the high one
          if (ctype == 3) memcpy(o, pal[s[0]], 3); else if (ctype == 0 || ctype == 4) o[0] = o[1] = o[2] = s[0]; else { o[0] = s[0]; o[1] = s[st]; o[2] = s[2 * st]; } } } } }
  if (orientation) *orientation = orient ? orient : xmp_orient; return im; }
}  // namespace mref::img
