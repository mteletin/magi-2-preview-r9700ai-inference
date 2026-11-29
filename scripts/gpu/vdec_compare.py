# Compare our decoder's raw RGB24 frames with the fork's decode of the same latents (first visible GPU; magi2-oracle image).
# usage: vdec_compare.py <latents.safetensors> <turbo_vae.safetensors> <ours.rgb> [out_prefix for PNGs of the worst frame]
import sys, time
sys.path.insert(0, "/src/fork")
import numpy as np, torch
from comfy.cli_args import args
args.cpu = False
import comfy.sd, comfy.utils
from safetensors.torch import load_file
lat = load_file(sys.argv[1])["video"]; sd, meta = comfy.utils.load_torch_file(sys.argv[2], return_metadata=True); vae = comfy.sd.VAE(sd=sd, metadata=meta)
t0 = time.time()
with torch.inference_mode(): pix = vae.decode(lat, latent_format="magi2")
ref = (pix.reshape(-1, *pix.shape[-3:]).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8); print("fork decode %.1f s -> %s" % (time.time() - t0, ref.shape), flush=True)
ours = np.fromfile(sys.argv[3], dtype=np.uint8).reshape(ref.shape); d = ours.astype(np.int16) - ref.astype(np.int16); ad = np.abs(d)
mse = (d.astype(np.float64) ** 2).mean(); per = ad.reshape(ref.shape[0], -1).mean(1)
print("ours vs fork, 8-bit: mean abs %.4f levels, max %d, differing %.2f%%, PSNR %.2f dB; values off by more than 2: %.4f%%, more than 8: %.5f%%" % (ad.mean(), ad.max(), 100 * (ad > 0).mean(), 10 * np.log10(255 ** 2 / max(mse, 1e-12)), 100 * (ad > 2).mean(), 100 * (ad > 8).mean()))
print("per frame mean abs: min %.4f, median %.4f, max %.4f (frame %d)" % (per.min(), np.median(per), per.max(), per.argmax()))
if len(sys.argv) > 4:
    from PIL import Image
    k = int(per.argmax()); Image.fromarray(ours[k]).save(sys.argv[4] + "_ours.png"); Image.fromarray(ref[k]).save(sys.argv[4] + "_fork.png"); Image.fromarray((np.clip(ad[k].astype(np.int32) * 16, 0, 255)).astype(np.uint8)).save(sys.argv[4] + "_diff_x16.png")
