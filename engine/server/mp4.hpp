// Minimal MP4 (ISO base media file format) writer: one H.264 video track and one AAC audio track.
//   - "fast start": the index (moov) comes before the media data, so a player can start while the file is still arriving
//   - samples are interleaved in chunks of about one second (video chunk, audio chunk, ...)
//   - B-frames: composition offsets (ctts) plus an edit list that removes the decoder delay; AAC: an edit list that removes the
//     encoder's priming samples, so audio and video start together and the track lasts exactly as long as the PCM that went in
//   - colour: BT.709, limited range, written both in the sample entry (colr / nclx) and by the encoder in the stream itself
// Only what these clips need: 32-bit sizes and offsets (files below 4 GB), one sample description per track.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
namespace mp4 {
struct Buf { std::vector<uint8_t> d;
  void u8(uint32_t v) { d.push_back((uint8_t)v); } void u16(uint32_t v) { u8(v >> 8); u8(v); } void u24(uint32_t v) { u8(v >> 16); u16(v); } void u32(uint32_t v) { u16(v >> 16); u16(v); }
  void cc(const char* s) { d.insert(d.end(), s, s + 4); } void zeros(int n) { d.insert(d.end(), n, 0); } void bytes(const uint8_t* p, size_t n) { d.insert(d.end(), p, p + n); }
  size_t box(const char* type) { const size_t o = d.size(); u32(0); cc(type); return o; }
  size_t full(const char* type, uint32_t version, uint32_t flags) { const size_t o = box(type); u8(version); u24(flags); return o; }
  void end(size_t o) { const uint32_t n = (uint32_t)(d.size() - o); d[o] = (uint8_t)(n >> 24); d[o + 1] = (uint8_t)(n >> 16); d[o + 2] = (uint8_t)(n >> 8); d[o + 3] = (uint8_t)n; } };
struct VSample { std::vector<uint8_t> data; long pts = 0, dts = 0; bool key = false; };   // decode order; pts / dts in frames; data = NAL units with 4-byte lengths
struct Video { int width = 0, height = 0; uint32_t timescale = 12800, ticks = 512; std::vector<uint8_t> sps, pps; std::vector<VSample> s; };
struct Audio { uint32_t rate = 44100, bitrate = 0; int channels = 2, frame = 1024, priming = 1024; long samples = 0; std::vector<uint8_t> asc; std::vector<std::vector<uint8_t>> pkt; };   // samples: PCM samples that went in

static const uint32_t kMatrix[9] = {0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000};
inline void matrix(Buf& b) { for (uint32_t v : kMatrix) b.u32(v); }
struct Chunk { int track; long first, n; uint64_t off; };   // samples [first, first + n) of a track; off = offset inside mdat

// moov for the given chunk plan; base = file offset of the first byte of media data
inline Buf moov(const Video& V, const Audio& A, const std::vector<Chunk>& ch, uint64_t base) { Buf b; const uint32_t MS = 1000; const long nv = (long)V.s.size(), na = (long)A.pkt.size();
  const uint64_t vdur_media = (uint64_t)nv * V.ticks, vdur = vdur_media * MS / V.timescale, adur = (uint64_t)A.samples * MS / A.rate, dur = std::max(vdur, adur);
  const long delay = nv ? V.s[0].pts - V.s[0].dts : 0;   // frames between the first decode time and the first presentation time
  const size_t mv = b.box("moov");
  { const size_t o = b.full("mvhd", 0, 0); b.u32(0); b.u32(0); b.u32(MS); b.u32((uint32_t)dur); b.u32(0x00010000); b.u16(0x0100); b.zeros(10); matrix(b); b.zeros(24); b.u32(3); b.end(o); }
  for (int t = 0; t < 2; ++t) { const bool vid = t == 0; const long n = vid ? nv : na; const size_t tr = b.box("trak");
    { const size_t o = b.full("tkhd", 0, 3); b.u32(0); b.u32(0); b.u32(t + 1); b.u32(0); b.u32((uint32_t)(vid ? vdur : adur)); b.zeros(8); b.u16(0); b.u16(vid ? 0 : 1); b.u16(vid ? 0 : 0x0100); b.u16(0); matrix(b); b.u32(vid ? (uint32_t)V.width << 16 : 0); b.u32(vid ? (uint32_t)V.height << 16 : 0); b.end(o); }
    { const size_t e = b.box("edts"); const size_t o = b.full("elst", 0, 0); b.u32(1); b.u32((uint32_t)(vid ? vdur : adur)); b.u32(vid ? (uint32_t)(delay * V.ticks) : (uint32_t)A.priming); b.u32(0x00010000); b.end(o); b.end(e); }
    const size_t md = b.box("mdia");
    { const size_t o = b.full("mdhd", 0, 0); b.u32(0); b.u32(0); b.u32(vid ? V.timescale : A.rate); b.u32((uint32_t)(vid ? vdur_media : (uint64_t)na * A.frame)); b.u16(0x55C4); b.u16(0); b.end(o); }
    { const size_t o = b.full("hdlr", 0, 0); b.u32(0); b.cc(vid ? "vide" : "soun"); b.zeros(12); const char* nm = vid ? "VideoHandler" : "SoundHandler"; b.bytes((const uint8_t*)nm, strlen(nm) + 1); b.end(o); }
    const size_t mi = b.box("minf");
    if (vid) { const size_t o = b.full("vmhd", 0, 1); b.zeros(8); b.end(o); } else { const size_t o = b.full("smhd", 0, 0); b.zeros(4); b.end(o); }
    { const size_t di = b.box("dinf"); const size_t dr = b.full("dref", 0, 0); b.u32(1); const size_t u = b.full("url ", 0, 1); b.end(u); b.end(dr); b.end(di); }
    const size_t st = b.box("stbl");
    { const size_t sd = b.full("stsd", 0, 0); b.u32(1);
      if (vid) { const size_t e = b.box("avc1"); b.zeros(6); b.u16(1); b.zeros(16); b.u16(V.width); b.u16(V.height); b.u32(0x00480000); b.u32(0x00480000); b.u32(0); b.u16(1); b.zeros(32); b.u16(0x0018); b.u16(0xFFFF);
        { const size_t c = b.box("avcC"); b.u8(1); b.u8(V.sps[1]); b.u8(V.sps[2]); b.u8(V.sps[3]); b.u8(0xFF); b.u8(0xE1); b.u16((uint32_t)V.sps.size()); b.bytes(V.sps.data(), V.sps.size()); b.u8(1); b.u16((uint32_t)V.pps.size()); b.bytes(V.pps.data(), V.pps.size());
          if (V.sps[1] == 100 || V.sps[1] == 110 || V.sps[1] == 122 || V.sps[1] == 144) { b.u8(0xFD); b.u8(0xF8); b.u8(0xF8); b.u8(0); }   // High profiles: chroma 4:2:0, 8 bits, no SPS extension
          b.end(c); }
        { const size_t c = b.box("colr"); b.cc("nclx"); b.u16(1); b.u16(1); b.u16(1); b.u8(0); b.end(c); }   // BT.709 primaries, transfer and matrix; limited range
        { const size_t c = b.box("pasp"); b.u32(1); b.u32(1); b.end(c); }
        b.end(e); }
      else { const size_t e = b.box("mp4a"); b.zeros(6); b.u16(1); b.zeros(8); b.u16(A.channels); b.u16(16); b.u32(0); b.u32(A.rate << 16);
        { const size_t c = b.full("esds", 0, 0); const uint32_t asc = (uint32_t)A.asc.size(), dc = 13 + 2 + asc, es = 3 + 2 + dc + 3;
          b.u8(0x03); b.u8(es); b.u16(2); b.u8(0); b.u8(0x04); b.u8(dc); b.u8(0x40); b.u8(0x15); b.u24(0); b.u32(A.bitrate); b.u32(A.bitrate); b.u8(0x05); b.u8(asc); b.bytes(A.asc.data(), asc); b.u8(0x06); b.u8(1); b.u8(0x02); b.end(c); }
        b.end(e); }
      b.end(sd); }
    { const size_t o = b.full("stts", 0, 0); b.u32(1); b.u32((uint32_t)n); b.u32(vid ? V.ticks : (uint32_t)A.frame); b.end(o); }
    if (vid) { std::vector<std::pair<uint32_t, uint32_t>> runs; for (long i = 0; i < nv; ++i) { const uint32_t off = (uint32_t)((V.s[i].pts - V.s[i].dts) * V.ticks); if (!runs.empty() && runs.back().second == off) ++runs.back().first; else runs.push_back({1, off}); }
      { const size_t o = b.full("ctts", 0, 0); b.u32((uint32_t)runs.size()); for (auto& r : runs) { b.u32(r.first); b.u32(r.second); } b.end(o); }
      { const size_t o = b.full("stss", 0, 0); uint32_t k = 0; for (auto& s : V.s) k += s.key; b.u32(k); for (long i = 0; i < nv; ++i) if (V.s[i].key) b.u32((uint32_t)i + 1); b.end(o); } }
    { const size_t o = b.full("stsc", 0, 0); std::vector<uint32_t> per; for (auto& c : ch) if (c.track == t) per.push_back((uint32_t)c.n); std::vector<std::pair<uint32_t, uint32_t>> e; for (size_t i = 0; i < per.size(); ++i) if (e.empty() || e.back().second != per[i]) e.push_back({(uint32_t)i + 1, per[i]});
      b.u32((uint32_t)e.size()); for (auto& x : e) { b.u32(x.first); b.u32(x.second); b.u32(1); } b.end(o); }
    { const size_t o = b.full("stsz", 0, 0); b.u32(0); b.u32((uint32_t)n); for (long i = 0; i < n; ++i) b.u32((uint32_t)(vid ? V.s[i].data.size() : A.pkt[i].size())); b.end(o); }
    { const size_t o = b.full("stco", 0, 0); uint32_t k = 0; for (auto& c : ch) k += c.track == t; b.u32(k); for (auto& c : ch) if (c.track == t) b.u32((uint32_t)(base + c.off)); b.end(o); }
    b.end(st); b.end(mi); b.end(md); b.end(tr); }
  b.end(mv); return b; }

inline bool write(const std::string& path, const Video& V, const Audio& A, std::string& err) { if (V.s.empty() || V.sps.size() < 4 || V.pps.empty()) { err = "no video samples"; return false; }
  // chunk plan: about one second of video, then the audio packets up to the same time
  std::vector<Chunk> ch; const long nv = (long)V.s.size(), na = (long)A.pkt.size(); const long vper = std::max<long>(1, V.timescale / V.ticks), aper = std::max<long>(1, (long)(A.rate / A.frame) + 1); uint64_t off = 0;
  for (long v = 0, a = 0; v < nv || a < na;) { if (v < nv) { const long n = std::min(vper, nv - v); ch.push_back({0, v, n, off}); for (long i = v; i < v + n; ++i) off += V.s[i].data.size(); v += n; }
    if (a < na) { const long n = v >= nv ? na - a : std::min(aper, na - a); ch.push_back({1, a, n, off}); for (long i = a; i < a + n; ++i) off += A.pkt[i].size(); a += n; } }
  Buf ft; { const size_t o = ft.box("ftyp"); ft.cc("isom"); ft.u32(0x200); ft.cc("isom"); ft.cc("iso2"); ft.cc("avc1"); ft.cc("mp41"); ft.end(o); }
  const size_t msz = moov(V, A, ch, 0).d.size(); const uint64_t base = ft.d.size() + msz + 8; if (base + off > 0xFFFFFFF0ull) { err = "clip too large for this writer"; return false; }
  const Buf mv = moov(V, A, ch, base); const std::string tmp = path + ".part"; FILE* f = fopen(tmp.c_str(), "wb"); if (!f) { err = "cannot create " + tmp; return false; }
  bool ok = fwrite(ft.d.data(), 1, ft.d.size(), f) == ft.d.size() && fwrite(mv.d.data(), 1, mv.d.size(), f) == mv.d.size(); Buf h; h.u32((uint32_t)(off + 8)); h.cc("mdat"); ok = ok && fwrite(h.d.data(), 1, 8, f) == 8;
  for (auto& c : ch) for (long i = c.first; i < c.first + c.n && ok; ++i) { const std::vector<uint8_t>& d = c.track == 0 ? V.s[i].data : A.pkt[i]; ok = fwrite(d.data(), 1, d.size(), f) == d.size(); }
  ok = (fclose(f) == 0) && ok; if (!ok) { remove(tmp.c_str()); err = "write error on " + tmp; return false; } if (rename(tmp.c_str(), path.c_str()) != 0) { err = "cannot rename to " + path; return false; } return true; }
}  // namespace mp4
