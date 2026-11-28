# Baseline: the fork's own Triton MoE kernel (weight-only int8, bf16 hi/lo activations) on gfx1201, one head, same shape as moe_i8.
import sys, time, json, glob, torch
sys.path.insert(0, "/src/fork")
import comfy.ldm.magi2.model as m
from safetensors import safe_open
print("triton available:", m._HAS_TRITON, "| device", torch.cuda.get_device_name(0))
D = glob.glob("/root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/diffusion_models/")[0]
idx = json.load(open(D + "magi2_preview_int8_convrot.safetensors.index.json"))["weight_map"]
def load(name, sl):
    with safe_open(D + idx[name], "pt") as f: return f.get_slice(name)[sl]
L, head, E, K = 20, 0, 256, 6; p = f"block.layers.{L}.mlp.moe_mlp."; dev = "cuda:0"; sl = slice(head * E, (head + 1) * E)
qg = load(p + "gate_proj.weight", sl).to(dev); qu = load(p + "up_proj.weight", sl).to(dev); qd = load(p + "down_proj.weight", sl).to(dev)
sgs = load(p + "gate_proj.weight_scale", slice(None)).reshape(-1, 1280)[sl].to(dev).float().contiguous(); sus = load(p + "up_proj.weight_scale", slice(None)).reshape(-1, 1280)[sl].to(dev).float().contiguous(); sds = load(p + "down_proj.weight_scale", slice(None)).reshape(-1, 256)[sl].to(dev).float().contiguous()
views = ((qg.transpose(1, 2), sgs, 256, False), (qu.transpose(1, 2), sus, 256, False), (qd.transpose(1, 2), sds, 256, False))
for T in (4915, 57651):
    torch.manual_seed(0); x = torch.randn(T, 1, 256, device=dev).to(torch.bfloat16)
    ind = torch.rand(T, E, device=dev).topk(K, dim=-1).indices.unsqueeze(0); pr = torch.rand(1, T, K, device=dev) + 0.5; pr = pr / pr.sum(-1, keepdim=True) * 4.9
    try:
        out = m._flash_mh_moe_int8_views(x, pr, ind, views, E); torch.cuda.synchronize()
    except Exception as ex:
        print("fork Triton MoE FAILED:", type(ex).__name__, str(ex)[:300]); break
    t = time.perf_counter(); R = 5
    for _ in range(R): out = m._flash_mh_moe_int8_views(x, pr, ind, views, E)
    torch.cuda.synchronize(); el = (time.perf_counter() - t) / R; ops = 2.0 * T * K * 3 * 256 * 1280
    # fp32 reference for the first 32 tokens
    H = m._build_hadamard(256, device=dev, dtype=torch.float32); ref = torch.zeros(32, 256, device=dev)
    for tkn in range(32):
        xr = (x[tkn, 0].float() @ H)
        for k in range(K):
            e = int(ind[0, tkn, k]); g = (qg[e].float() @ xr) * sgs[e]; u = (qu[e].float() @ xr) * sus[e]
            g = g.clamp(max=7.0); u = u.clamp(-7.0, 7.0) + 1.0; h = g * torch.sigmoid(1.702 * g) * u
            hr = (h.view(5, 256) @ H).reshape(-1); ref[tkn] += (qd[e].float() @ hr) * sds[e] * pr[0, tkn, k]
    err = float((out[:32, 0].float() - ref).norm() / ref.norm())
    print(f"fork Triton MoE (bf16 hi/lo), T={T}: {el*1e3:.3f} ms per head = {ops/el/1e12:.1f} TOPS-eq; err vs fp32 reference {err*100:.3f}%", flush=True)
