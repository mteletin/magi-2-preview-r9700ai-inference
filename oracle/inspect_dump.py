import sys, torch
from safetensors.torch import load_file
d = load_file(sys.argv[1])
for k in ("in.video", "in.audio", "in.context", "out.video", "out.audio"):
    t = d[k]; print(f"{k:10s} {tuple(t.shape)} rms {t.pow(2).mean().sqrt():.4f} nan {torch.isnan(t).any().item()}")
print("layer  shape            in_rms    out_rms   |out-in|/|in|")
for i in range(40):
    a, b = d[f"layer{i:02d}.in"], d[f"layer{i:02d}.out"]
    if i in (0, 1, 2, 3, 10, 20, 30, 36, 37, 38, 39):
        print(f"{i:5d}  {str(tuple(a.shape)):16s} {a.pow(2).mean().sqrt():8.3f} {b.pow(2).mean().sqrt():8.3f}   {((b-a).norm()/a.norm()):.4f}  nan={torch.isnan(b).any().item()}")
r = torch.tensor([((d[f'layer{i:02d}.out']-d[f'layer{i:02d}.in']).norm()/d[f'layer{i:02d}.in'].norm()).item() for i in range(40)])
print(f"per-layer relative update: mean {r.mean():.4f} min {r.min():.4f} max {r.max():.4f}")
