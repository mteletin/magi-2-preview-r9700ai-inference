# Pillow's side of the reference-image path, as fixed test vectors for engine/ref/include/mref/image.hpp:
#   resize cases:  Image.resize(size, LANCZOS) of RGB images (8-bit, two passes, 22-bit fixed-point coefficients)
#   pixel cases:   the fork's nodes_magi2.reference_pixels(image, width, height)
# Sources are synthetic (noise, edges, gradients, saturated blocks: the cases where the filter over- and undershoots) plus real images
# given on the command line. usage: oracle_ref_pixels.py <out.safetensors> [<image> ...]
# Dump: src_<k> [H][W][3] u8; rs_<k>_<w>x<h> u8 (plain resize); px_<k>_<width>x<height> u8 (reference_pixels)
import sys
sys.path.insert(0, "/src/fork")
import numpy as np, torch
from comfy.cli_args import args
args.cpu = True
from comfy_extras.nodes.nodes_magi2 import reference_pixels
from PIL import Image
from safetensors.torch import save_file
rng = np.random.default_rng(20261129)
def synth(w, h):
    y, x = np.mgrid[0:h, 0:w]; a = np.zeros((h, w, 3), np.float64)
    a[..., 0] = 127.5 + 127.5 * np.sin(x * 0.37 + y * 0.011); a[..., 1] = (x * 255.0 / max(1, w - 1)); a[..., 2] = 255.0 * (((x // 7) + (y // 5)) % 2)
    a += rng.normal(0, 40, a.shape); a = np.clip(a, 0, 255)
    if w > 40 and h > 40: a[h // 4:h // 2, w // 4:w // 2] = rng.integers(0, 2, (h // 2 - h // 4, w // 2 - w // 4, 3)) * 255   # saturated noise
    return a.round().astype(np.uint8)
sizes = [(640, 480), (480, 640), (1920, 1080), (1000, 1000), (37, 53), (3000, 2000), (896, 512), (897, 511), (2400, 150), (150, 2400), (64, 64), (1, 7), (5, 3)]
srcs = [synth(w, h) for (w, h) in sizes] + [np.asarray(Image.open(p).convert("RGB")).copy() for p in sys.argv[2:]]
targets = [(896, 512), (512, 896), (256, 144), (960, 544), (544, 544), (1280, 720)]
resizes = [(896, 504), (448, 448), (33, 77), (640, 480), (1023, 1), (1, 1), (2000, 1500), (640, 300), (301, 480)]
out = {}; n_px = n_rs = 0
for k, a in enumerate(srcs):
    out["src_%d" % k] = torch.from_numpy(a); pil = Image.fromarray(a); t = torch.from_numpy(a.astype(np.float32) / 255.0).unsqueeze(0)
    for (w, h) in targets:
        try: p = reference_pixels(t, w, h)
        except Exception as e: print("src %d %dx%d -> %dx%d: reference_pixels raised %s" % (k, a.shape[1], a.shape[0], w, h, type(e).__name__)); continue
        out["px_%d_%dx%d" % (k, w, h)] = (p[0] * 255).round().to(torch.uint8).contiguous(); n_px += 1
    if a.shape[0] * a.shape[1] <= 2100000:
        for (w, h) in resizes: out["rs_%d_%dx%d" % (k, w, h)] = torch.from_numpy(np.asarray(pil.resize((w, h), resample=Image.Resampling.LANCZOS)).copy()); n_rs += 1
save_file(out, sys.argv[1]); print("sources %d, reference_pixels cases %d, resize cases %d -> %s" % (len(srcs), n_px, n_rs, sys.argv[1]))
