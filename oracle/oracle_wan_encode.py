# Per-stage dump of the fork's reference-image path for one image (CPU, fp32): Pillow decode -> reference_pixels (letterbox on white,
# Lanczos, floor to multiples of 32) -> encode_reference (signed pixels rounded to bf16, fp32 Wan 2.2 encoder, first latent frame,
# normalised). For validating engine/ref/include/mref/{image,wan_enc}.hpp.
# usage: oracle_wan_encode.py <wan2.2_vae_fp32.safetensors> <out.safetensors> <width> <height> <image> [--stages] [--gpu]
# Dump (fp32 unless noted; one frame, so tensors are [C][H][W]):
#   src_u8 [H][W][3] u8 (the decoded file), pixels_u8 [h][w][3] u8 (reference_pixels), enc_in [3][h][w] (what the encoder receives),
#   with --stages: conv1, d<i>.<j> (every module of a down block), d<i> (block output incl. shortcut), mid0, mid1, mid2, head,
#   always: mu [48][h/16][w/16] (before normalisation), latent [48][h/16][w/16] (the reference latent)
import os, sys, time
sys.path.insert(0, "/src/fork")
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
from comfy.cli_args import args
args.cpu = "--gpu" not in sys.argv
import comfy.sd, comfy.utils
from comfy_extras.nodes.nodes_magi2 import SPATIAL_STRIDE, encode_reference, reference_pixels
from PIL import Image
from safetensors.torch import save_file
stages = "--stages" in sys.argv
argv = [a for a in sys.argv[1:] if not a.startswith("--")]
vae_path, out_path, width, height, path = argv[0], argv[1], int(argv[2]), int(argv[3]), argv[4]
width, height = width - width % SPATIAL_STRIDE, height - height % SPATIAL_STRIDE
sd, meta = comfy.utils.load_torch_file(vae_path, return_metadata=True); vae = comfy.sd.VAE(sd=sd, metadata=meta, dtype=torch.float32)
fm = vae.first_stage_model; enc = fm.encoder; out = {}
def keep(name):
    def hook(mod, inp, res): out[name] = res.detach().float().cpu()[0, :, 0].contiguous().clone()   # [1, C, 1, H, W] -> [C][H][W]
    return hook
if stages:
    enc.conv1.register_forward_hook(keep("conv1"))
    for i, blk in enumerate(enc.downsamples):
        blk.register_forward_hook(keep("d%d" % i))
        for j, m in enumerate(blk.downsamples): m.register_forward_hook(keep("d%d.%d" % (i, j)))
    for k, m in enumerate(enc.middle): m.register_forward_hook(keep("mid%d" % k))
    enc.head[2].register_forward_hook(keep("head"))
orig = fm.encode
def encode(x, *a, **kw):
    out["enc_in"] = x.detach().float().cpu()[0, :, 0].contiguous().clone(); mu = orig(x, *a, **kw); out["mu"] = mu.detach().float().cpu()[0, :, 0].contiguous().clone(); return mu
fm.encode = encode
src = Image.open(path).convert("RGB"); out["src_u8"] = torch.from_numpy(np.asarray(src).copy())
img = torch.from_numpy(np.asarray(src).astype(np.float32) / 255.0).unsqueeze(0)
pixels = reference_pixels(img, width, height); out["pixels_u8"] = (pixels[0] * 255).round().to(torch.uint8).contiguous()
t0 = time.time()
with torch.no_grad(): lat = encode_reference(vae, pixels).float().cpu().contiguous()
dt = time.time() - t0
out["latent"] = lat[0, :, 0].contiguous()
print("%s: %dx%d -> pixels %dx%d -> latent %s rms %.4f  encode %.2f s on %s" % (path, src.width, src.height, pixels.shape[2], pixels.shape[1], tuple(lat.shape), lat.pow(2).mean().sqrt(), dt, "cpu" if args.cpu else "gpu"))
for k in sorted(out): print("  %-10s %-22s %s" % (k, tuple(out[k].shape), out[k].dtype))
save_file(out, out_path, metadata={"image": path, "width": str(width), "height": str(height)})
print("saved", out_path)
