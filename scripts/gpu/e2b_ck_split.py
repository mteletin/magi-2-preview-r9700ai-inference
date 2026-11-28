# Split comfy-kitchen int8_linear (convrot) into prep (rotate+quantise) and GEMM core by timing the core call in isolation.
import sys, time, json, glob, torch
sys.path.insert(0, "/root/magi2/venvs/ck-target")
import comfy_kitchen as ck
from comfy_kitchen.backends import hip
from safetensors import safe_open
D = glob.glob("/root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/diffusion_models/")[0]
idx = json.load(open(D + "magi2_preview_int8_convrot.safetensors.index.json"))["weight_map"]
def load(name):
    with safe_open(D + idx[name], "pt") as f: return f.get_tensor(name)
core = {"t": 0.0, "n": 0, "which": ""}
def wrap(name):
    orig = getattr(hip._C, name)
    def f(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = orig(*a, **k); torch.cuda.synchronize(); core["t"] += time.perf_counter() - t; core["n"] += 1; core["which"] = name; return r
    setattr(hip._C, name, f)
for nm in ("int8_gemm", "int8_gemm_a_tiled128"): wrap(nm)
dev = "cuda:0"; torch.manual_seed(0)
for name in ("block.layers.20.attention.linear_qkv", "block.layers.20.attention.linear_proj", "block.layers.20.mlp.shared_expert_fc1", "block.layers.0.mlp.down_proj.0"):
    q = load(name + ".weight").to(dev); s = load(name + ".weight_scale").to(dev).float().reshape(-1); N, K = q.shape
    for M in (4096, 32768):
        x = torch.randn(M, K, device=dev).to(torch.bfloat16); zb = torch.zeros(N, device=dev, dtype=torch.bfloat16)
        f = lambda: ck.int8_linear(x, q, s, bias=zb, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256)
        for _ in range(3): f()
        torch.cuda.synchronize(); core["t"] = 0; core["n"] = 0; t = time.perf_counter(); R = 20
        for _ in range(R): f()
        torch.cuda.synchronize(); tot = (time.perf_counter() - t) / R; tc = core["t"] / max(core["n"], 1); fl = 2 * M * N * K
        print(f"{name.split('layers.')[1]:28s} M={M:5d} N={N:5d} K={K:5d} | ck total {tot*1e3:7.3f} ms | core({core['which']}) {tc*1e3:7.3f} ms = {fl/tc/1e12:6.1f} TOPS | prep+rest {(tot-tc)*1e3:6.3f} ms", flush=True)
