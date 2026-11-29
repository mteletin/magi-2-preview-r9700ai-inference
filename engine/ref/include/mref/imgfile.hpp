// Image file -> 8-bit RGB, as the fork's LoadImage node delivers it: decode (png.hpp, jpeg.hpp), apply the EXIF orientation
// (PIL.ImageOps.exif_transpose), drop alpha. PNG and JPEG are decoded here; other formats are named in the error.
// Orientation values and Pillow's transposes (ImageOps.py @ 12.2.0): 2 mirror left-right, 3 rotate 180, 4 mirror top-bottom,
// 5 transpose (main diagonal), 6 rotate 90 clockwise, 7 transverse (other diagonal), 8 rotate 90 counter-clockwise.
#pragma once
#include <cstdio>
#include "jpeg.hpp"
#include "png.hpp"
namespace mref::img {
// "png", "jpeg", or the name of a format we recognise but do not decode; nullptr when unknown
inline const char* sniff(const uint8_t* p, size_t n) {
  if (n >= 8 && !memcmp(p, "\x89PNG\r\n\x1a\n", 8)) return "png"; if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) return "jpeg";
  if (n >= 12 && !memcmp(p, "RIFF", 4) && !memcmp(p + 8, "WEBP", 4)) return "webp"; if (n >= 6 && (!memcmp(p, "GIF87a", 6) || !memcmp(p, "GIF89a", 6))) return "gif"; if (n >= 2 && p[0] == 'B' && p[1] == 'M') return "bmp";
  if (n >= 4 && (!memcmp(p, "II*\0", 4) || !memcmp(p, "MM\0*", 4))) return "tiff";
  if (n >= 12 && !memcmp(p + 4, "ftyp", 4)) { if (!memcmp(p + 8, "avif", 4) || !memcmp(p + 8, "avis", 4)) return "avif"; if (!memcmp(p + 8, "heic", 4) || !memcmp(p + 8, "heix", 4) || !memcmp(p + 8, "mif1", 4) || !memcmp(p + 8, "msf1", 4) || !memcmp(p + 8, "hevc", 4)) return "heic"; return "an ISO media file"; }
  if (n >= 12 && !memcmp(p, "\0\0\0\x0cjP  ", 8)) return "jpeg2000"; return nullptr; }
// Pillow's Image.transpose for the EXIF orientation o (1 or 0: unchanged)
inline Image apply_orientation(const Image& in, int o) { if (o < 2 || o > 8) return in; const int w = in.w, h = in.h; const bool swap = o >= 5; Image out(swap ? h : w, swap ? w : h);
#pragma omp parallel for schedule(static)
  for (int Y = 0; Y < out.h; ++Y) { uint8_t* d = out.row(Y); for (int X = 0; X < out.w; ++X) { int x, y;
      switch (o) { case 2: x = w - 1 - X; y = Y; break; case 3: x = w - 1 - X; y = h - 1 - Y; break; case 4: x = X; y = h - 1 - Y; break; case 5: x = Y; y = X; break; case 6: x = Y; y = h - 1 - X; break; case 7: x = w - 1 - Y; y = h - 1 - X; break; default: x = w - 1 - Y; y = X; break; }
      memcpy(d + 3 * X, in.row(y) + 3 * x, 3); } }
  return out; }
struct FileInfo { const char* format = ""; int width = 0, height = 0, orientation = 0; };   // size as stored, before the orientation is applied
// throws std::runtime_error with a message meant for the person who uploaded the file
inline Image decode_image(const uint8_t* p, size_t n, FileInfo* info = nullptr) { const char* f = sniff(p, n); FileInfo fi; Image im;
  if (!f) throw std::runtime_error("unrecognised image file (PNG and JPEG are supported)");
  if (!strcmp(f, "png")) im = decode_png(p, n, &fi.orientation); else if (!strcmp(f, "jpeg")) im = decode_jpeg(p, n, &fi.orientation); else throw std::runtime_error(std::string("unsupported image format: ") + f + " (PNG and JPEG are supported)");
  fi.format = f; fi.width = im.w; fi.height = im.h; if (info) *info = fi; return fi.orientation > 1 ? apply_orientation(im, fi.orientation) : im; }
inline std::vector<uint8_t> read_bytes(const std::string& path) { FILE* f = fopen(path.c_str(), "rb"); if (!f) throw std::runtime_error("cannot open " + path); std::vector<uint8_t> b; uint8_t tmp[65536]; size_t r; while ((r = fread(tmp, 1, sizeof tmp, f)) > 0) b.insert(b.end(), tmp, tmp + r); fclose(f); return b; }
inline Image load_file(const std::string& path, FileInfo* info = nullptr) { const std::vector<uint8_t> b = read_bytes(path); return decode_image(b.data(), b.size(), info); }
}  // namespace mref::img
