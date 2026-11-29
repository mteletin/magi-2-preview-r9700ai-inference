# Raw RGB24 frames (from our GPU decoder, engine/hip/rt/vdec_test decode) + raw float32 stereo PCM at 44.1 kHz (from our audio
# decoder, engine/ref/build/adec_validate decode ... out.f32) -> MP4 (H.264 + AAC) and a 16-bit WAV next to it. No PyTorch here:
# only PyAV / FFmpeg for the two encoders and the container.
# usage: mux_rgb.py <frames.rgb> <width> <height> <audio.f32> <out_prefix> [--fps25]
import sys, time, wave
import numpy as np, av
from fractions import Fraction
rgb, W, H, pcm, prefix = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]; fps25 = "--fps25" in sys.argv; sr = 44100
w = np.fromfile(pcm, dtype=np.float32).reshape(-1, 2)
with wave.open(prefix + ".wav", "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(sr); f.writeframes((w * 32767).astype("<i2").tobytes())
print(f"audio: {w.shape[0]/sr:.2f}s x 2 ch, peak {np.abs(w).max():.3f}, rms {np.sqrt((w**2).mean()):.4f} -> {prefix}.wav", flush=True)
frames = np.memmap(rgb, dtype=np.uint8, mode="r").reshape(-1, H, W, 3); t1 = time.time()
c = av.open(prefix + ".mp4", "w"); vs = c.add_stream("libx264", rate=25); vs.width, vs.height = W // 2 * 2, H // 2 * 2; vs.pix_fmt = "yuv420p"; vs.time_base = Fraction(1, 25) if fps25 else Fraction(2, 25)
as_ = c.add_stream("aac", rate=sr); as_.layout = "stereo"
for i in range(frames.shape[0]):
    img = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[i, : vs.height, : vs.width]), format="rgb24"); img.pts = i
    for p in vs.encode(img): c.mux(p)
for p in vs.encode(): c.mux(p)
af = av.AudioFrame.from_ndarray(np.ascontiguousarray(w.T), format="fltp", layout="stereo"); af.sample_rate = sr; af.pts = 0
for p in as_.encode(af): c.mux(p)
for p in as_.encode(): c.mux(p)
c.close(); print(f"video: {frames.shape[0]} frames {W}x{H} encoded ({time.time()-t1:.1f}s)\nmp4 -> {prefix}.mp4")
