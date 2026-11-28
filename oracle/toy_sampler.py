import sys; sys.path.insert(0, "/src/fork")
import torch
from comfy.cli_args import args
args.cpu = True
from comfy.k_diffusion.sampling import sample_uni_pc_flow
from comfy.samplers import flow_unipc_scheduler
class MS: shift = 7.0
for steps in (4, 10, 25):
    sig = flow_unipc_scheduler(MS(), steps); x = torch.linspace(-1, 1, 64).view(1, 64)
    out = sample_uni_pc_flow(lambda x, s, **k: 0.3 * x + 0.7 * (1.0 - s.view(-1, 1)), x.clone(), sig, disable=True)
    print(f"FORK steps={steps}:", " ".join(f"{float(out[0, j]):.7f}" for j in (0, 1, 31, 62, 63)), f" sum {float(out.double().sum()):.7f}")
