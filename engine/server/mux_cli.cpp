// Raw RGB24 frames + raw float32 stereo PCM (44.1 kHz) -> MP4 with our writer and the statically linked encoders (encode.hpp).
// usage: mp4_mux <frames.rgb> <width> <height> <audio.f32> <out.mp4> [--fps25] [--aac <kb/s, default 256>] [--crf <default 23>]
//   12.5 fps unless --fps25 (a refined clip has twice the frames)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "encode.hpp"
static std::vector<uint8_t> slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET); std::vector<uint8_t> d(n); if (fread(d.data(), 1, n, f) != (size_t)n) { perror(p); exit(1); } fclose(f); return d; }
int main(int argc, char** argv) { if (argc < 6) { fprintf(stderr, "usage: mp4_mux <frames.rgb> <width> <height> <audio.f32> <out.mp4> [--fps25] [--aac kbps] [--crf n]\n"); return 1; }
  const int W = atoi(argv[2]), H = atoi(argv[3]); bool fps25 = false; enc::Settings S; for (int i = 6; i < argc; ++i) { if (!strcmp(argv[i], "--fps25")) fps25 = true; else if (!strcmp(argv[i], "--aac") && i + 1 < argc) S.aac_bitrate = atoi(argv[++i]) * 1000; else if (!strcmp(argv[i], "--crf") && i + 1 < argc) S.crf = atoi(argv[++i]); }
  const std::vector<uint8_t> rgb = slurp(argv[1]), pcm = slurp(argv[4]); const long frames = (long)(rgb.size() / ((size_t)W * H * 3)), samples = (long)(pcm.size() / 8); std::string err; enc::Stats T;
  if (!enc::write_mp4(argv[5], rgb.data(), frames, W, H, fps25 ? 25 : 25, fps25 ? 1 : 2, (const float*)pcm.data(), samples, 44100, S, err, &T)) { fprintf(stderr, "mp4_mux: %s\n", err.c_str()); return 1; }
  printf("%ld frames %dx%d at %s fps, %.2f s of audio -> %s: colour conversion %.2f s, H.264 %.2f s (%.0f kb/s), AAC %.2f s (%.0f kb/s), file %.2f s\n", frames, W, H, fps25 ? "25" : "12.5", samples / 44100.0, argv[5], T.convert_s, T.h264_s,
         T.video_bytes * 8.0 / 1000 / (frames * (fps25 ? 0.04 : 0.08)), T.aac_s, T.audio_bytes * 8.0 / 1000 / (samples / 44100.0), T.write_s); return 0; }
