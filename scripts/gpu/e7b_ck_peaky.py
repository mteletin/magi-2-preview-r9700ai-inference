import sys, time, torch
sys.path.insert(0, "/root/magi2/venvs/ck-target")
from comfy_kitchen import sage_attention as sa
dev = "cuda:0"; H, D, S = 6, 128, 57651; scale = D ** -0.5
for std in (1.0, 3.0):
    torch.manual_seed(0); q = (torch.randn(1, H, S, D, device=dev) * std).to(torch.bfloat16); k = (torch.randn(1, H, S, D, device=dev) * std).to(torch.bfloat16); v = torch.randn(1, H, S, D, device=dev).to(torch.bfloat16)
    qi = q[:, :, :256].float(); ref = torch.softmax((qi @ k.float().transpose(-1, -2)) * scale, -1) @ v.float()
    o = sa.int8_attention(q, k, v, scale=scale); e = float((o[:, :, :256].float() - ref).norm() / ref.norm())
    torch.cuda.synchronize(); t = time.perf_counter(); [sa.int8_attention(q, k, v, scale=scale) for _ in range(3)]; torch.cuda.synchronize(); el = (time.perf_counter() - t) / 3
    print(f"ck int8_attention S={S} qk_std={std}: {el*1e3:.1f} ms  {4*H*S*S*D/el/1e12:.1f} TOPS-eq  err {e*100:.2f}%", flush=True)
