# E7: attention throughput per GPU at MAGI-2 sizes (TP4 share: 6 heads x 128), torch SDPA bf16 vs comfy-kitchen INT8 attention.
import sys, time, torch, torch.nn.functional as F
sys.path.insert(0, "/root/magi2/venvs/ck-target")
import comfy_kitchen as ck
from comfy_kitchen import sage_attention as sa
def t_sync(fn, reps=3):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps
dev = "cuda:0"; H, D = 6, 128; scale = D ** -0.5
for name, S in (("272p 448x256", 14336 + 300), ("480p 848x480", 50880 + 300), ("720p 1280x720", 115200 + 300)):
    torch.manual_seed(0)
    q = torch.randn(1, H, S, D, device=dev, dtype=torch.bfloat16); k = torch.randn_like(q); v = torch.randn_like(q)
    fl = 4 * H * S * S * D; line = f"{name:14s} S={S:6d}:"
    # fp32 reference on 256 query rows of head 0
    qi = q[:, :1, :256].float(); ref = torch.softmax((qi @ k[:, :1].float().transpose(-1, -2)) * scale, -1) @ v[:, :1].float()
    try:
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION, torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
            o = F.scaled_dot_product_attention(q, k, v, scale=scale); e = float((o[:, :1, :256].float() - ref).norm() / ref.norm())
            tb = t_sync(lambda: F.scaled_dot_product_attention(q, k, v, scale=scale))
        line += f" SDPA bf16 {fl/tb/1e12:6.1f} TFLOPS ({tb*1e3:8.1f} ms, err {e*100:.2f}%)"
    except Exception as ex: line += f" SDPA FAILED {str(ex)[:60]}"
    try:
        o = sa.int8_attention(q, k, v, scale=scale); e = float((o[:, :1, :256].float() - ref).norm() / ref.norm())
        ti = t_sync(lambda: sa.int8_attention(q, k, v, scale=scale))
        line += f" | ck INT8 {fl/ti/1e12:6.1f} TOPS-eq ({ti*1e3:8.1f} ms, err {e*100:.2f}%)"
    except Exception as ex: line += f" | ck INT8 FAILED {str(ex)[:80]}"
    print(line, flush=True); del q, k, v; torch.cuda.empty_cache()
