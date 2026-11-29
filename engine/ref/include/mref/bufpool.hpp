// Reuse of large work buffers. The decoders and the image encoder allocate their feature maps per layer: 100-260 MB each, used
// once and freed. The allocator maps such a block from the system, the first write to every page faults, and freeing unmaps it
// on one thread: measured on the audio decoder, 1.2 of its 2.0 seconds were this, outside any parallel work. Blocks of 1 MB and
// more are therefore kept and handed out again (to requests they fit without wasting more than half); the contents are not
// cleared, as with a fresh allocation the callers already had to initialise what they read.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <new>
#include <vector>
namespace mref {
struct BufPool { static constexpr size_t kMin = 1u << 20, kHdr = 64; std::mutex m; std::vector<void*> free_; size_t held = 0, limit = (size_t)4 << 30;   // bytes kept at most
  static size_t& cap(void* base) { return *(size_t*)base; }
  void* get(size_t bytes) { bytes = (bytes + 63) / 64 * 64; if (bytes >= kMin) { std::lock_guard<std::mutex> l(m); long best = -1;
      for (long i = 0; i < (long)free_.size(); ++i) { const size_t c = cap(free_[i]); if (c >= bytes && c <= 2 * bytes && (best < 0 || c < cap(free_[best]))) best = i; }
      if (best >= 0) { void* b = free_[best]; free_[best] = free_.back(); free_.pop_back(); held -= cap(b); return (char*)b + kHdr; } }
    void* b = aligned_alloc(64, bytes + kHdr); if (!b) throw std::bad_alloc(); cap(b) = bytes; return (char*)b + kHdr; }
  void put(void* p) { if (!p) return; void* b = (char*)p - kHdr; const size_t c = cap(b); if (c < kMin) { free(b); return; } std::lock_guard<std::mutex> l(m);
    while (!free_.empty() && held + c > limit) { long big = 0; for (long i = 1; i < (long)free_.size(); ++i) if (cap(free_[i]) > cap(free_[big])) big = i; held -= cap(free_[big]); free(free_[big]); free_[big] = free_.back(); free_.pop_back(); }
    if (c > limit) { free(b); return; } free_.push_back(b); held += c; }
  void clear() { std::lock_guard<std::mutex> l(m); for (void* b : free_) free(b); free_.clear(); held = 0; } };
inline BufPool& bufpool() { static BufPool* p = new BufPool; return *p; }
}  // namespace mref
