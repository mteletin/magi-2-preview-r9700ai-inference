# Time the fork's own refiner (PyTorch, first visible GPU) on a random latent, for the head-to-head with our engine.
# usage: oracle_refiner_gpu_time.py <refiner.safetensors>   env ORACLE_SHAPE="T,H,W,Lt" (latent sizes), ORACLE_REPS (default 2)
import os, sys, time
sys.path.insert(0, "/src/fork")
import torch
from comfy.cli_args import args
args.cpu = False
import comfy.model_management as mm
import comfy.sd
T, H, W, LT = [int(v) for v in os.environ.get("ORACLE_SHAPE", "63,34,60,69").split(",")]
model = comfy.sd.load_diffusion_model(sys.argv[1]); dm = model.model.diffusion_model
dev = mm.get_torch_device(); print("device", dev, "model dtype", dm.dtype, "tokens", T * H * W, flush=True)
g = torch.Generator().manual_seed(1); video = torch.randn(1, 48, T, H, W, generator=g); ctx = torch.randn(1, LT, 5120, generator=g) * 0.5
mm.load_models_gpu([model])
for i in range(int(os.environ.get("ORACLE_REPS", "2"))):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad(): out = dm(video.to(dev), torch.tensor([500.0], device=dev), ctx.to(dev))
    torch.cuda.synchronize(); print("forward %d: %.2f s, peak %.1f GB, out %s %s rms %.4f" % (i, time.time() - t0, torch.cuda.max_memory_allocated() / 1e9, tuple(out.shape), out.dtype, out.float().pow(2).mean().sqrt().item()), flush=True)
