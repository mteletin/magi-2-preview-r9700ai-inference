# How precise must the mHC logit weights be? logits = rms_norm(x) @ phi feed sigmoids and a Sinkhorn (smooth, no discrete decision).
# Compare, on the real bf16 stream state: weights as 1 bf16 part, 2 parts (hi+mid), exact fp32; and the noise the bf16 STATE already causes.
import json, struct, os, glob, numpy as np
D = glob.glob("/root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/diffusion_models")[0]
wm = json.load(open(os.path.join(D, "magi2_preview_int8_convrot.safetensors.index.json")))["weight_map"]
def st(p, names):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; out = {}
        for k in names:
            a, b = h[k]["data_offsets"]; f.seek(base + a); out[k] = np.frombuffer(f.read(b - a), dtype=np.float32).reshape(h[k]["shape"]).copy()
    return out
def w(name): return st(os.path.join(D, wm[name]), [name])[name]
def bf(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32); u = (u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000); return u.view(np.float32)
sig = lambda z: 1 / (1 + np.exp(-z))
def coef(lg, a, b):
    ms = 1 / np.sqrt(12288.0); pre = sig(a[0] * ms * lg[:, :4] + b[0]); post = 2 * sig(a[1] * ms * lg[:, 4:8] + b[1]); M = a[2] * ms * lg[:, 8:].reshape(-1, 4, 4) + b[2]
    M = np.exp(M - M.max((1, 2), keepdims=True))
    for _ in range(20): M = M / (M.sum(1, keepdims=True) + 1e-12); M = M / (M.sum(2, keepdims=True) + 1e-12)
    return np.concatenate([pre, post, M.reshape(-1, 16)], 1)
nv, na = 4608, 250
for L in (0, 20):
    d = st(f"/root/magi2/runs/layer_dump/L{L:02d}.safetensors", ["x_in", "x_after_attn", "lg_attn", "lg_mlp"]); p = f"block.layers.{L}."; norm = w(p + "mhc_norm.weight").reshape(-1, 12288)
    for br, xk, lk in (("attn", "x_in", "lg_attn"), ("mlp", "x_after_attn", "lg_mlp")):
        phi = w(p + f"mhc_phi_fused_{br}"); a = [float(w(p + f"mhc_alpha_{k}_{br}")[0]) for k in ("pre", "post", "res")]; b = [w(p + f"mhc_bias_pre_{br}"), w(p + f"mhc_bias_post_{br}"), w(p + f"mhc_bias_res_{br}")]
        xb = bf(d[xk]).astype(np.float64); r = 1 / np.sqrt((xb ** 2).mean(1, keepdims=True) + 1e-6); T = xb.shape[0]; lgs = {k: np.zeros((T, 24)) for k in ("exact", "p1", "p2")}
        for m in range(norm.shape[0]):
            sl = slice(0, T) if norm.shape[0] == 1 else (slice(0, nv), slice(nv, nv + na), slice(nv + na, T))[m]
            Wf = ((norm[m] + 1)[:, None] * phi).astype(np.float32); hi = bf(Wf); mid = bf(Wf - hi)
            lgs["exact"][sl] = (xb[sl] @ Wf.astype(np.float64)) * r[sl]; lgs["p1"][sl] = (xb[sl] @ hi.astype(np.float64)) * r[sl]; lgs["p2"][sl] = (xb[sl] @ (hi.astype(np.float64) + mid)) * r[sl]
        ce = coef(lgs["exact"], a, b); cc = coef(d[lk].astype(np.float64), a, b); rel = lambda x, y: np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())
        print(f"L{L:02d} {br:4s} alphas pre/post/res {a[0]:.3f} {a[1]:.3f} {a[2]:.3f} | logit rms {np.sqrt((lgs['exact']**2).mean()):.1f} | phi bf16-exact: {bool((bf(phi)==phi).all())}")
        print(f"   noise already caused by the bf16 STATE (fp32-state CPU logits vs exact on bf16 state): logits rel {rel(d[lk], lgs['exact']):.2e}, coefficients max |d| {np.abs(cc-ce).max():.2e} rms {np.sqrt(((cc-ce)**2).mean()):.2e}")
        for k, nm in (("p1", "1 bf16 part "), ("p2", "2 bf16 parts")):
            c = coef(lgs[k], a, b); print(f"   weights as {nm}: logits rel {rel(lgs[k], lgs['exact']):.2e}, coefficients max |d| {np.abs(c-ce).max():.2e} rms {np.sqrt(((c-ce)**2).mean()):.2e}")
