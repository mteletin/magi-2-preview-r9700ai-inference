# Raw RGB24 frames (from our GPU decoder, engine/hip/rt/vdec_test decode) + the audio latent of a latents file -> MP4 (+ WAV).
# The audio is decoded with the fork's Stable Audio Open VAE code, as oracle_decode.py does.
# usage: mux_rgb.py <frames.rgb> <width> <height> <latents.safetensors> <out_prefix> <stable_audio_ckpt> [--gpu] [--fps25]
import os, sys, time, wave
sys.path.insert(0, "/src/fork")
import numpy as np, torch
from fractions import Fraction
from comfy.cli_args import args
args.cpu = "--gpu" not in sys.argv
import av, comfy.sd
from safetensors.torch import load_file
rgb, W, H, lat_path, prefix, sa_ckpt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]; fps25 = "--fps25" in sys.argv
lat = load_file(lat_path); t0 = time.time(); sr = 44100
audio_vae = comfy.sd.load_checkpoint_guess_config(sa_ckpt, output_vae=True, output_clip=False)[2]
with torch.no_grad(): wav = audio_vae.decode(lat["audio"], latent_format="magi2")
w = wav[0].float().clamp(-1, 1).cpu().numpy()
with wave.open(prefix + ".wav", "wb") as f: f.setnchannels(w.shape[1]); f.setsampwidth(2); f.setframerate(sr); f.writeframes((w * 32767).astype("<i2").tobytes())
print(f"audio: {w.shape[0]/sr:.2f}s x {w.shape[1]} ch, peak {np.abs(w).max():.3f}, rms {np.sqrt((w**2).mean()):.4f}  ({time.time()-t0:.1f}s) -> {prefix}.wav", flush=True)
frames = np.memmap(rgb, dtype=np.uint8, mode="r").reshape(-1, H, W, 3); t1 = time.time()
c = av.open(prefix + ".mp4", "w"); vs = c.add_stream("libx264", rate=25); vs.width, vs.height = W // 2 * 2, H // 2 * 2; vs.pix_fmt = "yuv420p"; vs.time_base = Fraction(1, 25) if fps25 else Fraction(2, 25)
as_ = c.add_stream("aac", rate=sr); as_.layout = "stereo" if w.shape[1] == 2 else "mono"
for i in range(frames.shape[0]):
    img = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[i, : vs.height, : vs.width]), format="rgb24"); img.pts = i
    for p in vs.encode(img): c.mux(p)
for p in vs.encode(): c.mux(p)
af = av.AudioFrame.from_ndarray(np.ascontiguousarray(w.T.astype(np.float32)), format="fltp", layout=as_.layout.name); af.sample_rate = sr; af.pts = 0
for p in as_.encode(af): c.mux(p)
for p in as_.encode(): c.mux(p)
c.close(); print(f"video: {frames.shape[0]} frames {W}x{H} encoded ({time.time()-t1:.1f}s)\nmp4 -> {prefix}.mp4")
