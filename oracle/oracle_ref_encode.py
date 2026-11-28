# Reference images -> normalised Wan 2.2 latents for MAGI-2, with the fork's own code (nodes_magi2.reference_pixels + encode_reference:
# letterbox on white to the clip's long edge, floor to multiples of 32, Lanczos; [-1,1] pixels rounded to bf16; fp32 encoder mean,
# first latent frame, normalised). Output: ref_latent_<k> [1,48,1,h,w] for image k in "<Figure k+1>" order, plus the prepared pixels as PNG.
# usage: oracle_ref_encode.py <wan2.2_vae_fp32.safetensors> <out.safetensors> <width> <height> <image> [<image> ...] [--gpu]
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
argv = [a for a in sys.argv[1:] if a != "--gpu"]
vae_path, out_path, width, height = argv[0], argv[1], int(argv[2]), int(argv[3]); images = argv[4:]
width, height = width - width % SPATIAL_STRIDE, height - height % SPATIAL_STRIDE
sd, meta = comfy.utils.load_torch_file(vae_path, return_metadata=True); vae = comfy.sd.VAE(sd=sd, metadata=meta, dtype=torch.float32)   # SandAI encodes references with the fp32 encoder, also on a GPU
out = {}
for k, path in enumerate(images):
    t0 = time.time(); img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0).unsqueeze(0)
    pixels = reference_pixels(img, width, height)
    with torch.no_grad(): lat = encode_reference(vae, pixels).float().cpu().contiguous()
    out[f"ref_latent_{k}"] = lat
    Image.fromarray((pixels[0].numpy() * 255).round().astype(np.uint8)).save(os.path.splitext(out_path)[0] + f"_ref{k}.png")
    print(f"<Figure {k+1}> {path}: {img.shape[2]}x{img.shape[1]} -> pixels {pixels.shape[2]}x{pixels.shape[1]} -> latent {tuple(lat.shape)} rms {lat.pow(2).mean().sqrt():.3f}  ({time.time()-t0:.1f}s)", flush=True)
save_file(out, out_path, metadata={"images": "|".join(images), "width": str(width), "height": str(height)})
print("saved", out_path)
