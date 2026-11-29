# Check an MP4 written by our muxer (engine/server/encode.hpp + mp4.hpp) with an independent reader (PyAV / FFmpeg in the oracle
# image): container fields, frame count and timestamps, colour round trip against the source RGB frames, audio against the source
# PCM (alignment and difference). Optionally the same measurements for a reference MP4 of the same clip written by the PyAV path.
# usage: mp4_check.py <ours.mp4> <frames.rgb> <width> <height> <audio.f32> [reference.mp4]
import sys, av, numpy as np
path, rgbp, W, H, pcmp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
src = np.memmap(rgbp, dtype=np.uint8, mode="r").reshape(-1, H, W, 3); pcm = np.fromfile(pcmp, dtype=np.float32).reshape(-1, 2)
def yuv2rgb(f, m):   # f: yuv420p frame -> RGB float, limited range, BT.709 or BT.601 matrix, bilinear chroma (left-sited horizontally)
    y = f.to_ndarray(format="yuv420p").astype(np.float32); h, w = f.height, f.width; Y = y[:h]; U = y[h:h + h // 4].reshape(h // 2, w // 2); V = y[h + h // 4:].reshape(h // 2, w // 2)   # PyAV returns the three planes one after the other, w values per row
    def up(c):
        c = np.repeat(c, 2, axis=0); o = np.empty((h, w), np.float32); o[:, 0::2] = c; r = np.concatenate([c[:, 1:], c[:, -1:]], axis=1); o[:, 1::2] = 0.5 * (c + r); return o
    U = up(U) - 128; V = up(V) - 128; Y = (Y - 16) * (255 / 219.0); kr, kb = (0.2126, 0.0722) if m == 709 else (0.299, 0.114); kg = 1 - kr - kb
    R = Y + V * (255 / 224.0) * 2 * (1 - kr); B = Y + U * (255 / 224.0) * 2 * (1 - kb); G = (Y - kr * R - kb * B) / kg; return np.clip(np.stack([R, G, B], -1), 0, 255)
def psnr(a, b): return 10 * np.log10(255.0 ** 2 / max(((a - b) ** 2).mean(), 1e-12))
def report(p, label):
    c = av.open(p); v = c.streams.video[0]; a = c.streams.audio[0]; cc = v.codec_context
    print("%s: %s | brands %s | video %s %s %dx%d, %d frames, rate %s, time base %s, duration %.3f s, start %.3f s, %d kb/s, colour primaries/trc/space/range %s/%s/%s/%s | audio %s %s %d Hz %s, duration %.3f s, start %.3f s, %d kb/s" % (
        label, p.split("/")[-1], c.metadata.get("compatible_brands"), cc.name, cc.profile, v.width, v.height, v.frames, v.average_rate, v.time_base, float(v.duration * v.time_base), float((v.start_time or 0) * v.time_base), (v.bit_rate or 0) // 1000,
        cc.color_primaries, cc.color_trc, cc.colorspace, cc.color_range, a.codec_context.name, a.profile, a.rate, a.layout.name, float(a.duration * a.time_base), float((a.start_time or 0) * a.time_base), (a.bit_rate or 0) // 1000))
    pts = []; q709 = []; q601 = []; keys = 0; idx = set(np.linspace(0, src.shape[0] - 1, 9).round().astype(int).tolist())
    for i, f in enumerate(c.decode(video=0)):
        pts.append(f.pts); keys += f.key_frame
        if i in idx: s = src[i].astype(np.float32); q709.append(psnr(yuv2rgb(f, 709), s)); q601.append(psnr(yuv2rgb(f, 601), s))
    d = np.diff(pts); print("   decoded %d frames (source %d), pts step %s, first pts %s, key frames %d; RGB round trip on 9 frames: %.2f dB reading as BT.709, %.2f dB reading as BT.601" % (len(pts), src.shape[0], sorted(set(d.tolist())), pts[0], keys, np.mean(q709), np.mean(q601)))
    c.seek(0); au = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1).T.astype(np.float64); best = (-1e30, 0)
    for lag in list(range(-2200, 2201, 8)) + list(range(-64, 65)):
        x = au[max(lag, 0) + 4096: max(lag, 0) + 4096 + 80000, 0]; y = pcm[max(-lag, 0) + 4096: max(-lag, 0) + 4096 + 80000, 0]; n = min(len(x), len(y)); cv = float(np.dot(x[:n], y[:n]))
        if cv > best[0]: best = (cv, lag)
    lag = best[1]; n = min(au.shape[0] - max(lag, 0), pcm.shape[0] - max(-lag, 0)); x = au[max(lag, 0): max(lag, 0) + n]; y = pcm[max(-lag, 0): max(-lag, 0) + n].astype(np.float64); e = x - y
    print("   decoded audio: %d samples (source %d), lag against the source %d samples, difference %.1f dB below the signal" % (au.shape[0], pcm.shape[0], lag, 20 * np.log10(np.sqrt((y ** 2).mean()) / np.sqrt((e ** 2).mean()))))
report(path, "ours")
if len(sys.argv) > 6: report(sys.argv[6], "reference (PyAV path)")
