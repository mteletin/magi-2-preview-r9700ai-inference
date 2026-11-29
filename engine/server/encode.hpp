// RGB frames + PCM -> MP4 (H.264 + AAC), without Python and without FFmpeg's container or scaling code.
// Ours: the colour conversion and the MP4 writer (mp4.hpp). Library code, linked statically (operator decision 2026-11-29):
//   x264 (libx264.a) for H.264 and FFmpeg's native AAC encoder (libavcodec.a + libavutil.a, built with nothing else enabled);
//   scripts/build_codecs.sh builds both into third_party/codecs.
// Settings: H.264 High, preset medium, constant quality (CRF 23, x264's default and what the earlier PyAV path produced);
// AAC-LC at 256 kb/s (operator, 2026-11-29; the earlier path used the encoder's default 128 kb/s).
// Colour: BT.709, limited range, signalled in the stream and in the container. (The earlier path converted with BT.601 and left
// the file untagged, which players commonly read as BT.709 for HD: C071.)
#pragma once
extern "C" {
#include <stdint.h>
#include <x264.h>
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/log.h>
}
#include <chrono>
#include <cmath>
#include "mp4.hpp"
namespace enc {
struct Settings { int crf = 23, aac_bitrate = 256000; const char* preset = "medium"; };
struct Stats { double convert_s = 0, h264_s = 0, aac_s = 0, write_s = 0; long video_bytes = 0, audio_bytes = 0; };
// RGB24 [H][W][3] -> I420 (W, H even). BT.709, limited range, 15-bit fixed point (within half a level of the exact value).
// Chroma is sited as H.264 assumes by default: on the even luma columns horizontally ([1 2 1] / 4) and midway between two rows.
// Single-threaded: the caller converts several frames at once.
inline void rgb_to_i420(const uint8_t* rgb, int W, int H, uint8_t* Y, uint8_t* U, uint8_t* V) {
  for (int y = 0; y < H; ++y) { const uint8_t* p = rgb + (size_t)y * W * 3; uint8_t* o = Y + (size_t)y * W;
    for (int x = 0; x < W; ++x) o[x] = (uint8_t)((5983 * p[3 * x] + 20127 * p[3 * x + 1] + 2032 * p[3 * x + 2] + (16 << 15) + 16384) >> 15); }   // 0.2126, 0.7152, 0.0722 x 219/255
  for (int cy = 0; cy < H / 2; ++cy) { const uint8_t* r0 = rgb + (size_t)(2 * cy) * W * 3; const uint8_t* r1 = r0 + (size_t)W * 3; uint8_t* u = U + (size_t)cy * (W / 2); uint8_t* v = V + (size_t)cy * (W / 2);
    for (int cx = 0; cx < W / 2; ++cx) { const int x = 2 * cx, xl = x > 0 ? x - 1 : 0, xr = x + 1 < W ? x + 1 : W - 1; int c[3];
      for (int k = 0; k < 3; ++k) c[k] = r0[3 * xl + k] + 2 * r0[3 * x + k] + r0[3 * xr + k] + r1[3 * xl + k] + 2 * r1[3 * x + k] + r1[3 * xr + k];   // 8 x the filtered value
      u[cx] = (uint8_t)((-412 * c[0] - 1387 * c[1] + 1799 * c[2] + (128 << 15) + 16384) >> 15); v[cx] = (uint8_t)((1799 * c[0] - 1634 * c[1] - 165 * c[2] + (128 << 15) + 16384) >> 15); } }
}
// rgb: [frames][H][W][3]; frame rate fps_num / fps_den; pcm: [samples][2] float in [-1, 1] at `rate` Hz. Writes path atomically.
inline bool write_mp4(const std::string& path, const uint8_t* rgb, long frames, int W, int H, int fps_num, int fps_den, const float* pcm, long samples, int rate, const Settings& S, std::string& err, Stats* st = nullptr) {
  auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; Stats local; Stats& T = st ? *st : local; T = Stats();
  if (W % 2 || H % 2 || frames < 1) { err = "bad frame size"; return false; }
  mp4::Video V; V.width = W; V.height = H; V.timescale = 12800; V.ticks = (uint32_t)((uint64_t)12800 * fps_den / fps_num); if ((uint64_t)V.ticks * fps_num != (uint64_t)12800 * fps_den) { err = "unsupported frame rate"; return false; }
  // ---- H.264
  { x264_param_t p; if (x264_param_default_preset(&p, S.preset, nullptr) < 0) { err = "x264 preset"; return false; }
    p.i_csp = X264_CSP_I420; p.i_width = W; p.i_height = H; p.i_fps_num = fps_num; p.i_fps_den = fps_den; p.i_timebase_num = fps_den; p.i_timebase_den = fps_num; p.b_vfr_input = 0;
    p.rc.i_rc_method = X264_RC_CRF; p.rc.f_rf_constant = (float)S.crf; p.b_repeat_headers = 0; p.b_annexb = 0; p.vui.i_colorprim = 1; p.vui.i_transfer = 1; p.vui.i_colmatrix = 1; p.vui.b_fullrange = 0; p.i_log_level = X264_LOG_WARNING;
    if (x264_param_apply_profile(&p, "high") < 0) { err = "x264 profile"; return false; }
    x264_t* h = x264_encoder_open(&p); if (!h) { err = "x264 could not be opened"; return false; }
    x264_nal_t* nal = nullptr; int nn = 0; if (x264_encoder_headers(h, &nal, &nn) < 0) { x264_encoder_close(h); err = "x264 headers"; return false; }
    for (int i = 0; i < nn; ++i) { if (nal[i].i_type == NAL_SPS) V.sps.assign(nal[i].p_payload + 4, nal[i].p_payload + nal[i].i_payload); else if (nal[i].i_type == NAL_PPS) V.pps.assign(nal[i].p_payload + 4, nal[i].p_payload + nal[i].i_payload); }
    constexpr long NB = 24; const size_t ysz = (size_t)W * H, fsz = ysz * 3 / 2; std::vector<uint8_t> yuv((size_t)NB * fsz); x264_picture_t pic, out; x264_picture_init(&pic); pic.img.i_csp = X264_CSP_I420; pic.img.i_plane = 3;
    pic.img.i_stride[0] = W; pic.img.i_stride[1] = W / 2; pic.img.i_stride[2] = W / 2;
    auto take = [&](int size) { if (size <= 0) return; mp4::VSample s; s.data.assign(nal[0].p_payload, nal[0].p_payload + size); s.pts = (long)out.i_pts; s.dts = (long)out.i_dts; s.key = out.b_keyframe != 0; T.video_bytes += size; V.s.push_back(std::move(s)); };
    for (long f0 = 0; f0 < frames; f0 += NB) { const long nb = std::min(NB, frames - f0); double t0 = now();   // a batch of frames is converted in parallel (one thread per frame), then handed to the encoder in order
#pragma omp parallel for schedule(static)
      for (long i = 0; i < nb; ++i) { uint8_t* d = yuv.data() + (size_t)i * fsz; rgb_to_i420(rgb + (size_t)(f0 + i) * ysz * 3, W, H, d, d + ysz, d + ysz + ysz / 4); }
      double t1 = now(); T.convert_s += t1 - t0;
      for (long i = 0; i < nb; ++i) { uint8_t* d = yuv.data() + (size_t)i * fsz; pic.img.plane[0] = d; pic.img.plane[1] = d + ysz; pic.img.plane[2] = d + ysz + ysz / 4; pic.i_pts = f0 + i;
        const int sz = x264_encoder_encode(h, &nal, &nn, &pic, &out); if (sz < 0) { x264_encoder_close(h); err = "x264 encode failed"; return false; } take(sz); }
      T.h264_s += now() - t1; }
    const double t1 = now(); while (x264_encoder_delayed_frames(h) > 0) { const int sz = x264_encoder_encode(h, &nal, &nn, nullptr, &out); if (sz < 0) { x264_encoder_close(h); err = "x264 flush failed"; return false; } take(sz); }
    x264_encoder_close(h); T.h264_s += now() - t1; if ((long)V.s.size() != frames) { err = "x264 returned " + std::to_string(V.s.size()) + " of " + std::to_string(frames) + " frames"; return false; } }
  // ---- AAC
  mp4::Audio A; A.rate = (uint32_t)rate; A.channels = 2; A.samples = samples; A.bitrate = (uint32_t)S.aac_bitrate;
  { const double t0 = now(); av_log_set_level(AV_LOG_ERROR); const AVCodec* c = avcodec_find_encoder(AV_CODEC_ID_AAC); if (!c) { err = "AAC encoder missing from the build"; return false; } AVCodecContext* ctx = avcodec_alloc_context3(c);
    ctx->sample_fmt = AV_SAMPLE_FMT_FLTP; ctx->sample_rate = rate; av_channel_layout_default(&ctx->ch_layout, 2); ctx->bit_rate = S.aac_bitrate; ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (avcodec_open2(ctx, c, nullptr) < 0) { avcodec_free_context(&ctx); err = "AAC encoder could not be opened"; return false; }
    A.frame = ctx->frame_size; A.priming = ctx->initial_padding; A.asc.assign(ctx->extradata, ctx->extradata + ctx->extradata_size);
    AVFrame* fr = av_frame_alloc(); AVPacket* pk = av_packet_alloc(); fr->format = AV_SAMPLE_FMT_FLTP; fr->sample_rate = rate; av_channel_layout_copy(&fr->ch_layout, &ctx->ch_layout); fr->nb_samples = A.frame; bool ok = av_frame_get_buffer(fr, 0) >= 0;
    auto drain = [&] { while (ok) { const int r = avcodec_receive_packet(ctx, pk); if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break; if (r < 0) { ok = false; break; } A.pkt.emplace_back(pk->data, pk->data + pk->size); T.audio_bytes += pk->size; av_packet_unref(pk); } };
    for (long pos = 0; pos < samples && ok; pos += A.frame) { const int n = (int)std::min<long>(A.frame, samples - pos); ok = av_frame_make_writable(fr) >= 0; if (!ok) break; fr->nb_samples = n; fr->pts = pos;
      float* l = (float*)fr->data[0]; float* r = (float*)fr->data[1]; for (int i = 0; i < n; ++i) { l[i] = pcm[(pos + i) * 2]; r[i] = pcm[(pos + i) * 2 + 1]; }
      ok = avcodec_send_frame(ctx, fr) >= 0; drain(); }
    if (ok) { ok = avcodec_send_frame(ctx, nullptr) >= 0; drain(); }
    av_frame_free(&fr); av_packet_free(&pk); avcodec_free_context(&ctx); T.aac_s = now() - t0; if (!ok || A.pkt.empty()) { err = "AAC encoding failed"; return false; } }
  const double t0 = now(); const bool ok = mp4::write(path, V, A, err); T.write_s = now() - t0; return ok; }
}  // namespace enc
