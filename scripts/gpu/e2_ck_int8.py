# E2: comfy-kitchen HIP int8_linear (W8A8 + online ConvRot rotation) vs torch bf16 on MAGI-2 shapes with REAL weights.
import sys, time, json, torch
sys.path.insert(0, "/root/magi2/venvs/ck-target")
import comfy_kitchen as ck
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
from safetensors import safe_open
import glob
D = glob.glob("/root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/diffusion_models/")[0]
idx = json.load(open(D + "magi2_preview_int8_convrot.safetensors.index.json"))["weight_map"]
def load(name):
    with safe_open(D + idx[name], "pt") as f: return f.get_tensor(name)
def t_sync(fn, reps=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps
dev = "cuda:0"; torch.manual_seed(0); H = _build_hadamard(256, device=dev, dtype=torch.float32)
print("hip backend available:", ck.list_backends()["hip"]["available"])
for name in ("block.layers.20.attention.linear_qkv", "block.layers.20.attention.linear_proj", "block.layers.20.mlp.shared_expert_fc1", "block.layers.0.mlp.down_proj.0"):
    q = load(name + ".weight").to(dev); s = load(name + ".weight_scale").to(dev).float().reshape(-1); N, K = q.shape
    w_orig = _rotate_activation((q.float() * s[:, None]), H, 256)  # un-rotate to original basis (H symmetric, H*H = I)
    w_bf16 = w_orig.to(torch.bfloat16)
    for M in (4096, 16384, 32768):
        x = (torch.randn(M, K, device=dev) * 1.0).to(torch.bfloat16)
        zb = torch.zeros(N, device=dev, dtype=torch.bfloat16)
        y_ck = ck.int8_linear(x, q, s, bias=zb, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256)
        y_ref = (x.float() @ w_orig.t()); y_bf = x @ w_bf16.t()
        e_ck = float((y_ck.float() - y_ref).norm() / y_ref.norm()); e_bf = float((y_bf.float() - y_ref).norm() / y_ref.norm())
        tc = t_sync(lambda: ck.int8_linear(x, q, s, bias=zb, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256)); tb = t_sync(lambda: x @ w_bf16.t())
        fl = 2 * M * N * K
        print(f"{name.split('layers.')[1]:28s} M={M:5d} N={N:5d} K={K:5d} | ck W8A8 {fl/tc/1e12:6.1f} TOPS-eq ({tc*1e3:6.2f} ms) err {e_ck*100:.2f}% | torch bf16 {fl/tb/1e12:6.1f} TFLOPS ({tb*1e3:6.2f} ms) err {e_bf*100:.2f}% | speedup {tb/tc:.2f}x", flush=True)
