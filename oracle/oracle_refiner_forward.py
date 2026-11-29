# Golden oracle for the MAGI-2 refiner: run the fork's Magi2RefinerModel on CPU for a small seeded input; dump the inputs, the
# pre-adapter output, every layer's attention-branch output and residual output, and the model output (video velocity).
# usage: oracle_refiner_forward.py <refiner.safetensors> <out.safetensors>   env ORACLE_SHAPE="T,H,W,Lt" (latent sizes)
# The shape should have partial blocks on every axis and at least one axis with 6+ blocks (block 8x4x4, radius 2,2,2), so that
# windows are clipped at the grid AND leave some blocks out.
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
T, H, W, LT = [int(v) for v in os.environ.get("ORACLE_SHAPE", "10,6,26,20").split(",")]
t0 = time.time()
model = comfy.sd.load_diffusion_model(CKPT)
dm = model.model.diffusion_model
print("loaded in %.1fs" % (time.time() - t0), type(model.model).__name__, type(dm).__name__, "device", mm.get_torch_device(), "model dtype", dm.dtype,
      "sampling", type(model.model.model_sampling).__name__, flush=True)
lay0 = dm.block.layers[0]
print("block", lay0.attention.block_size, "radius", lay0.attention.radius, "heads q/kv", lay0.attention.heads_q, lay0.attention.heads_kv, flush=True)
g = torch.Generator().manual_seed(4321)
video = torch.randn(1, 48, T, H, W, generator=g); ctx = torch.randn(1, LT, 5120, generator=g) * 0.5
timestep = torch.tensor([500.0])
dumps = {"in.video": video, "in.context": ctx}
def keep(name):
    def f(mod, inp, out):
        dumps[name] = out.detach().float().clone()
        if name in ("pre.out", "layer00.attn", "layer00.out", "layer01.out"): print(name, "dtype", out.dtype, tuple(out.shape), flush=True)
    return f
dm.pre_adapter.register_forward_hook(keep("pre.out"))
for i, layer in enumerate(dm.block.layers):
    layer.attention.register_forward_hook(keep(f"layer{i:02d}.attn")); layer.register_forward_hook(keep(f"layer{i:02d}.out"))
mm.load_models_gpu([model]) if hasattr(mm, "load_models_gpu") else None
t1 = time.time()
with torch.no_grad():
    out = dm(video, timestep, ctx)
print("forward %.1fs" % (time.time() - t1), tuple(out.shape), out.dtype, flush=True)
dumps["out.video"] = out.float().contiguous()
save_file({k: v.contiguous() for k, v in dumps.items()}, OUT)
print("saved", OUT, len(dumps), "tensors")
