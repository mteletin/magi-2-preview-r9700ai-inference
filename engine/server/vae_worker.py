# VAE side-process of the MAGI-2 daemon: the stages that still run the fork's PyTorch code (image encoder, audio decoder) and the MP4 writer.
#   encode_refs: reference images -> normalised Wan 2.2 latents (fork nodes_magi2.reference_pixels + encode_reference)
#   mux:         raw RGB24 frames and raw float32 PCM decoded by the server's own decoders -> MP4 (H.264 + AAC); without "pcm" the
#                audio latent is decoded here (Stable Audio Open VAE, the fork's code)
#   decode:      (the earlier path, kept as a fallback) latents -> audio + video (the fork's turbo decoder) -> MP4 (H.264 + AAC),
#                optional WAV. "fps25": true for a refined clip (25 fps instead of 12.5), in both ops
# Started once by magi2d with one GPU visible; models load on first use and stay resident; cached VRAM is returned after every call
# because the same card also holds the engine. Protocol: one JSON object per line on stdin, one JSON reply per line on the original
# stdout; everything else this process prints goes to stderr.
import json, os, sys, time, traceback, wave
from fractions import Fraction
proto = os.fdopen(os.dup(1), "w"); os.dup2(2, 1)   # keep stdout for the protocol only
sys.path.insert(0, os.environ.get("MAGI2_FORK", "/src/fork"))
import numpy as np, torch
from comfy.cli_args import args
args.cpu = os.environ.get("MAGI2_VAE_CPU", "") == "1"
import av
import comfy.sd, comfy.utils
from comfy_extras.nodes.nodes_magi2 import SPATIAL_STRIDE, encode_reference, reference_pixels
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file

PATHS = {k: os.environ[k] for k in ("MAGI2_WAN_VAE", "MAGI2_TURBO_VAE", "MAGI2_AUDIO_VAE")}
models = {}
def model(name):
    if name not in models:
        t0 = time.time()
        if name == "audio": models[name] = comfy.sd.load_checkpoint_guess_config(PATHS["MAGI2_AUDIO_VAE"], output_vae=True, output_clip=False)[2]
        else:
            sd, meta = comfy.utils.load_torch_file(PATHS["MAGI2_WAN_VAE" if name == "wan" else "MAGI2_TURBO_VAE"], return_metadata=True)
            # the reference encoder must run in fp32 (SandAI encodes images with the fp32 Wan 2.2 encoder)
            models[name] = comfy.sd.VAE(sd=sd, metadata=meta, dtype=torch.float32) if name == "wan" else comfy.sd.VAE(sd=sd, metadata=meta)
        print("vae_worker: loaded %s in %.1f s" % (name, time.time() - t0), file=sys.stderr, flush=True)
    return models[name]

def encode_refs(rq):
    width, height = rq["width"] - rq["width"] % SPATIAL_STRIDE, rq["height"] - rq["height"] % SPATIAL_STRIDE; out = {}; shapes = []
    for k, path in enumerate(rq["images"]):
        img = torch.from_numpy(np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB")).astype(np.float32) / 255.0).unsqueeze(0)   # upright, as the fork's LoadImage and the native path do
        with torch.no_grad(): lat = encode_reference(model("wan"), reference_pixels(img, width, height)).float().cpu().contiguous()
        out["ref_latent_%d" % k] = lat; shapes.append(list(lat.shape[-2:]))
    save_file(out, rq["out"]); return {"latents": shapes}

SR = 44100
def audio(rq, lat):
    with torch.no_grad(): wav = model("audio").decode(lat["audio"], latent_format="magi2")
    w = wav[0].float().clamp(-1, 1).cpu().numpy()
    if rq.get("wav"):
        with wave.open(rq["wav"], "wb") as f: f.setnchannels(w.shape[1]); f.setsampwidth(2); f.setframerate(SR); f.writeframes((w * 32767).astype("<i2").tobytes())
    return w

def write_mp4(rq, frames, w):
    # frames: uint8 [F, H, W, 3]. H.264 (libx264) + AAC (256 kb/s) in MP4; 12.5 fps, or 25 fps for a refined clip (twice the frames).
    # Fallback only: the server writes its MP4s itself (engine/server/encode.hpp)
    tmp = rq["mp4"] + ".part"; c = av.open(tmp, "w", format="mp4"); vs = c.add_stream("libx264", rate=25 if rq.get("fps25") else Fraction(25, 2)); vs.width, vs.height = frames.shape[2] // 2 * 2, frames.shape[1] // 2 * 2; vs.pix_fmt = "yuv420p"
    # (until 2026-11-29 this set a 2/25 time base on a 25 fps stream, which does NOT slow it down: 540p clips came out as 5 s of video)
    as_ = c.add_stream("aac", rate=SR); as_.layout = "stereo" if w.shape[1] == 2 else "mono"; as_.bit_rate = int(rq.get("aac_bitrate", 256000))
    for i in range(frames.shape[0]):
        img = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[i, : vs.height, : vs.width]), format="rgb24"); img.pts = i
        for p in vs.encode(img): c.mux(p)
    for p in vs.encode(): c.mux(p)
    af = av.AudioFrame.from_ndarray(np.ascontiguousarray(w.T.astype(np.float32)), format="fltp", layout=as_.layout.name); af.sample_rate = SR; af.pts = 0
    for p in as_.encode(af): c.mux(p)
    for p in as_.encode(): c.mux(p)
    c.close(); os.replace(tmp, rq["mp4"])
    return {"frames": int(frames.shape[0]), "width": int(vs.width), "height": int(vs.height), "audio_s": round(w.shape[0] / SR, 3), "audio_rms": float(np.sqrt((w ** 2).mean())), "audio_peak": float(np.abs(w).max())}

def decode(rq):
    lat = load_file(rq["latents"]); t0 = time.time(); w = audio(rq, lat); t1 = time.time()
    with torch.inference_mode(): frames = model("turbo").decode(lat["video"], latent_format="magi2")   # inference mode: the tiled fallback updates its output in place
    frames = (frames.reshape(-1, *frames.shape[-3:]).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8); t2 = time.time()
    res = write_mp4(rq, frames, w); res.update({"audio_decode_s": round(t1 - t0, 2), "video_decode_s": round(t2 - t1, 2), "mux_s": round(time.time() - t2, 2)}); return res

def mux(rq):
    # frames come decoded from the server's own GPU decoder as a raw RGB24 file, the audio as raw float32 PCM ("pcm"); without
    # "pcm" the audio latent of "latents" is decoded here with the fork's code
    t0 = time.time()
    if rq.get("pcm"): w = np.fromfile(rq["pcm"], dtype=np.float32).reshape(int(rq["samples"]), -1)   # decoded by the server's own audio decoder: [samples][channels], 44.1 kHz, already in [-1, 1]
    else: w = audio(rq, load_file(rq["latents"]))
    t1 = time.time()
    frames = np.memmap(rq["rgb"], dtype=np.uint8, mode="r", shape=(int(rq["frames"]), int(rq["height"]), int(rq["width"]), 3))
    res = write_mp4(rq, frames, w); del frames; res.update({"audio_decode_s": round(t1 - t0, 2), "mux_s": round(time.time() - t1, 2)}); return res

OPS = {"encode_refs": encode_refs, "decode": decode, "mux": mux, "ping": lambda rq: {"device": str(comfy.model_management.get_torch_device())}}
import comfy.model_management
print("vae_worker: ready on %s" % comfy.model_management.get_torch_device(), file=sys.stderr, flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    try:
        rq = json.loads(line); res = OPS[rq["op"]](rq); res["ok"] = True
    except Exception as e:
        traceback.print_exc(file=sys.stderr); res = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    proto.write(json.dumps(res) + "\n"); proto.flush()
