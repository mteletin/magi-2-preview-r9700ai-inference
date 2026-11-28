# Per-row vs per-(row, 256-group) INT8 activation scales on the REAL inputs of each dense linear (layer dumps), after the ConvRot rotation.
import json, struct, sys, numpy as np
def load(p, names):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; out = {}
        for k in names:
            if k not in h: continue
            a, b = h[k]["data_offsets"]; f.seek(base + a); out[k] = np.frombuffer(f.read(b - a), dtype=np.float32).reshape(h[k]["shape"])
    return out
h4 = np.ones((4, 4), np.float32); [h4.__setitem__((i, 3 - i), -1) for i in range(4)]
H16 = np.kron(h4, h4) / 4; H256 = np.kron(H16, H16).astype(np.float32)
def rot(x):
    T, K = x.shape; return (x.reshape(T, K // 256, 256) @ H256.T).reshape(T, K)
def q(x, s): return np.clip(np.rint(x / s), -127, 127) * s
def err(x, mode):
    T, K = x.shape
    if mode == "row": s = np.maximum(np.abs(x).max(1, keepdims=True) / 127, 1e-30); xq = q(x, s)
    else:
        g = x.reshape(T, K // 256, 256); s = np.maximum(np.abs(g).max(2, keepdims=True) / 127, 1e-30); xq = q(g, s).reshape(T, K)
    return xq
def rel(a, b, sl): return 100 * np.sqrt(((a[sl] - b[sl]) ** 2).sum() / (b[sl] ** 2).sum())
for f, items in (("L20", ["xn_attn", "att", "xn_mlp", "moe_out"]), ("L00", ["xn_attn", "att", "xn_mlp", "act"])):
    d = load(f"/root/magi2/runs/layer_dump/{f}.safetensors", items); nv, na = 4608, 250
    for k in items:
        x = rot(np.ascontiguousarray(d[k])); T = x.shape[0]; out = []
        g = x.reshape(T, -1, 256); gr = np.sqrt((g ** 2).mean(2)); spread = (gr.max(1) / np.maximum(gr.min(1), 1e-30))
        for mode in ("row", "group"):
            xq = err(x, mode); out.append("%s: v %.3f a %.3f t %.3f" % (mode, rel(xq, x, slice(0, nv)), rel(xq, x, slice(nv, nv + na)), rel(xq, x, slice(nv + na, T))))
        print(f"{f} {k:8s} K={x.shape[1]:5d} input quant err % | {out[0]} | {out[1]} | group-rms spread max/min: median {np.median(spread):.1f}, p95 {np.percentile(spread,95):.1f}")
