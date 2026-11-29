# Decode our MAGI-2 latents with the fork's own VAE code on CPU: audio (Stable Audio Open VAE, 44.1 kHz) -> WAV,
# video (MAGI-2 turbo decoder) -> MP4 at 12.5 fps with the audio muxed in.
# usage: oracle_decode.py <latents.safetensors> <out_prefix> <stable_audio_ckpt> <turbo_vae> [--no-video] [--gpu] [--fps25]
import os, sys, time, wave
from fractions import Fraction
sys.path.insert(0, "/src/fork")
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
from comfy.cli_args import args
args.cpu = "--gpu" not in sys.argv   # --gpu: decode with torch-ROCm on the first visible GPU (CPU video decode takes hours beyond thumbnail sizes)
import comfy.sd, comfy.utils
from safetensors.torch import load_file
lat_path, prefix, sa_ckpt, turbo = sys.argv[1:5]; do_video = "--no-video" not in sys.argv
fps2 = 2 if "--fps25" in sys.argv else 1   # --fps25: a refined clip (twice the latent frames) plays at 25 fps instead of 12.5
lat = load_file(lat_path)
t0 = time.time(); audio_vae = comfy.sd.load_checkpoint_guess_config(sa_ckpt, output_vae=True, output_clip=False)[2]
with torch.no_grad(): wav = audio_vae.decode(lat["audio"], latent_format="magi2")  # [B, samples, channels]
w = wav[0].float().clamp(-1, 1).cpu().numpy(); sr = 44100
with wave.open(prefix + ".wav", "wb") as f:
    f.setnchannels(w.shape[1]); f.setsampwidth(2); f.setframerate(sr); f.writeframes((w * 32767).astype("<i2").tobytes())
print(f"audio: {w.shape[0]/sr:.2f}s x {w.shape[1]} ch, peak {np.abs(w).max():.3f}, rms {np.sqrt((w**2).mean()):.4f}  ({time.time()-t0:.1f}s) -> {prefix}.wav", flush=True)
if do_video:
    import av
    sd, meta = comfy.utils.load_torch_file(turbo, return_metadata=True); vvae = comfy.sd.VAE(sd=sd, metadata=meta)
    t1 = time.time()
    with torch.inference_mode(): frames = vvae.decode(lat["video"], latent_format="magi2")  # inference mode: the tiled fallback (large clips) updates its output in place
    frames = frames.reshape(-1, *frames.shape[-3:]).float().clamp(0, 1).cpu().numpy()  # [F, H, W, 3]
    print(f"video: {frames.shape[0]} frames {frames.shape[2]}x{frames.shape[1]} ({time.time()-t1:.1f}s)", flush=True)
    c = av.open(prefix + ".mp4", "w"); vs = c.add_stream("libx264", rate=25 if fps2 == 2 else Fraction(25, 2)); vs.width, vs.height = frames.shape[2] // 2 * 2, frames.shape[1] // 2 * 2; vs.pix_fmt = "yuv420p"
    as_ = c.add_stream("aac", rate=sr); as_.layout = "stereo" if w.shape[1] == 2 else "mono"   # (until 2026-11-29 a 2/25 time base was set on a 25 fps stream here: 540p clips came out as 5 s of video)
    for i, fr in enumerate(frames):
        img = av.VideoFrame.from_ndarray((fr[: vs.height, : vs.width] * 255).astype(np.uint8), format="rgb24"); img.pts = i
        for p in vs.encode(img): c.mux(p)
    for p in vs.encode(): c.mux(p)
    af = av.AudioFrame.from_ndarray(np.ascontiguousarray(w.T.astype(np.float32)), format="fltp", layout=as_.layout.name); af.sample_rate = sr; af.pts = 0
    for p in as_.encode(af): c.mux(p)
    for p in as_.encode(): c.mux(p)
    c.close(); print("mp4 ->", prefix + ".mp4")
