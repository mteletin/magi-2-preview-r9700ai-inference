# Golden oracle: run the fork's MAGI-2 transformer on CPU for a tiny seeded input; dump inputs, per-layer hidden states, outputs.
import os, sys, time
sys.path.insert(0, "/src/fork")
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
from comfy.cli_args import args
args.cpu = True
import comfy.model_management as mm
import comfy.sd
from safetensors.torch import save_file
CKPT = sys.argv[1]; OUT = sys.argv[2]
T, H, W, LA, LT = [int(v) for v in os.environ.get("ORACLE_SHAPE", "2,4,4,8,16").split(",")]
t0 = time.time()
model = comfy.sd.load_diffusion_model(CKPT)
print("loaded in %.1fs" % (time.time() - t0), type(model.model).__name__, "device", mm.get_torch_device(), flush=True)
dm = model.model.diffusion_model
g = torch.Generator().manual_seed(1234)
video = torch.randn(1, 48, T, H, W, generator=g); audio = torch.randn(1, 64, LA, generator=g); ctx = torch.randn(1, LT, 5120, generator=g) * 0.5
sigma = 0.6; timestep = torch.tensor([sigma * 1000.0])
dumps = {"in.video": video, "in.audio": audio, "in.context": ctx, "in.timestep": timestep}
# ORACLE_REFS="h,w;h,w": reference images (random normalised latents [1,48,1,h,w] + random special tokens), as Magi2ImageToVideo attaches them
refs = []
for k, hw in enumerate([x for x in os.environ.get("ORACLE_REFS", "").split(";") if x]):
    rh, rw = [int(v) for v in hw.split(",")]
    ref = {"latent": torch.randn(1, 48, 1, rh, rw, generator=g), "token": (torch.randn(5120, generator=g) * 2.0).to(torch.bfloat16)}
    refs.append(ref); dumps[f"in.ref_latent_{k}"] = ref["latent"]; dumps[f"in.ref_token_{k}"] = ref["token"].float()
def hook(i):
    def f(mod, inp, out):
        dumps[f"layer{i:02d}.in"] = inp[0].detach().float().clone(); dumps[f"layer{i:02d}.out"] = out.detach().float().clone()
    return f
for i, layer in enumerate(dm.block.layers): layer.register_forward_hook(hook(i))
mm.load_models_gpu([model]) if hasattr(mm, "load_models_gpu") else None
t1 = time.time()
with torch.no_grad():
    out = dm([video, audio], timestep, ctx, magi2_refs=refs or None)
print("forward %.1fs" % (time.time() - t1), [tuple(o.shape) for o in out], flush=True)
dumps["out.video"], dumps["out.audio"] = out[0].float().contiguous(), out[1].float().contiguous()
save_file({k: v.contiguous() for k, v in dumps.items()}, OUT)
print("saved", OUT, len(dumps), "tensors")
