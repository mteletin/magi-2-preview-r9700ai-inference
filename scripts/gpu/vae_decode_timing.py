# Time the fork's turbo decoder on a latents file with different tilings (first visible GPU; magi2-oracle image).
# usage: vae_decode_timing.py <latents.safetensors> <turbo_vae.safetensors> <auto | tile_x,tile_y,overlap,tile_t>...   (tile_t 0 = all frames)
import os, sys, time
sys.path.insert(0, "/src/fork")
import torch
from comfy.cli_args import args
args.cpu = False
import comfy.sd, comfy.utils, comfy.model_management as mm
from safetensors.torch import load_file
lat = load_file(sys.argv[1])["video"]; turbo = sys.argv[2]
sd, meta = comfy.utils.load_torch_file(turbo, return_metadata=True); vae = comfy.sd.VAE(sd=sd, metadata=meta)
print("latent", tuple(lat.shape), "device", vae.device, "dtype", vae.vae_dtype, flush=True)
def run(name, fn):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    try:
        with torch.inference_mode(): out = fn()
        torch.cuda.synchronize(); print(f"{name}: {time.time()-t0:.1f} s, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB, out {tuple(out.shape)}", flush=True); return out
    except Exception as e:
        print(f"{name}: FAILED after {time.time()-t0:.1f} s: {type(e).__name__} {str(e)[:120]}", flush=True)
    finally:
        mm.soft_empty_cache()
ref = None
for spec in sys.argv[3:]:
    if spec == "auto": o = run("decode() automatic", lambda: vae.decode(lat, latent_format="magi2"))
    else:
        tx, ty, ov, tt = [int(v) for v in spec.split(",")]
        o = run(f"decode_tiled tile {tx}x{ty} overlap {ov} tile_t {tt}", lambda: vae.decode_tiled(lat, tile_x=tx, tile_y=ty, overlap=ov, tile_t=tt if tt else None, latent_format="magi2"))
    if o is not None:
        o = o.float().cpu()
        if ref is None: ref = o
        else: print("   vs first: mean abs diff %.5f, max %.4f" % ((o - ref).abs().mean().item(), (o - ref).abs().max().item()), flush=True)
