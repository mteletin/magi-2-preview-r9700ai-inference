// Robustness of the image decoders against damaged files: random mutations of valid files (byte changes, truncation, inserted and
// repeated ranges, 16-bit fields set to extremes) must end in a decoded image or a refusal, never in a memory error.
// Build with the sanitizers:  g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fopenmp -Iinclude tools/imgfuzz.cpp -o build/imgfuzz
//   imgfuzz <dir with image files> <iterations> [seed] [max file bytes]     env FUZZ_NO_CHECKSUMS=1: PNG chunk checksums are not verified
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>
#include "mref/imgfile.hpp"
using namespace mref;
int main(int argc, char** argv) { if (argc < 3) { fprintf(stderr, "usage: imgfuzz <dir> <iterations> [seed] [max bytes]\n"); return 1; }
  if (getenv("FUZZ_NO_CHECKSUMS")) zl::g_checksums = false;
  const long iters = atol(argv[2]); std::mt19937_64 rg(argc > 3 ? atol(argv[3]) : 1); const size_t maxb = argc > 4 ? atol(argv[4]) : 40000; std::vector<std::vector<uint8_t>> files;
  for (auto& e : std::filesystem::directory_iterator(argv[1])) { auto b = img::read_bytes(e.path().string()); if (!b.empty() && b.size() <= maxb) files.push_back(std::move(b)); }
  long ok = 0, refused = 0; std::map<std::string, long> why; printf("%zu seed files, %ld mutations\n", files.size(), iters);
  for (long it = 0; it < iters; ++it) { std::vector<uint8_t> b = files[rg() % files.size()]; const int nm = 1 + (int)(rg() % 4);
    for (int m = 0; m < nm && !b.empty(); ++m) { const int kind = (int)(rg() % 7); const size_t at = rg() % b.size();
      if (kind == 0) b[at] ^= (uint8_t)(1u << (rg() % 8)); else if (kind == 1) b[at] = (uint8_t)rg(); else if (kind == 2) b.resize(at);
      else if (kind == 3) { const size_t len = 1 + rg() % 64; std::vector<uint8_t> ins(len); for (auto& v : ins) v = (uint8_t)rg(); b.insert(b.begin() + at, ins.begin(), ins.end()); }
      else if (kind == 4) { const size_t len = std::min<size_t>(1 + rg() % 200, b.size() - at); std::vector<uint8_t> rep(b.begin() + at, b.begin() + at + len); b.insert(b.begin() + at, rep.begin(), rep.end()); }
      else if (kind == 5) { if (at + 1 < b.size()) { const int v = (int)(rg() % 4); b[at] = v == 0 ? 0 : v == 1 ? 0xFF : v == 2 ? 0x7F : 0x80; b[at + 1] = v == 2 ? 0xFF : (uint8_t)b[at]; } }
      else { const size_t len = std::min<size_t>(1 + rg() % 32, b.size() - at); b.erase(b.begin() + at, b.begin() + at + len); } }
    try { const img::Image im = img::decode_image(b.data(), b.size()); if ((size_t)im.w * im.h * 3 != im.px.size()) { printf("inconsistent image\n"); return 3; } ++ok; }
    catch (const std::bad_alloc&) { ++refused; why["out of memory"]++; }
    catch (const std::exception& e) { ++refused; std::string w = e.what(); if (w.size() > 44) w.resize(44); why[w]++; } }
  printf("decoded %ld, refused %ld\n", ok, refused); for (auto& kv : why) printf("  %7ld  %s\n", kv.second, kv.first.c_str()); printf("OK\n"); return 0; }
