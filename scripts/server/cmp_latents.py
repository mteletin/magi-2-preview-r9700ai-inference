#!/usr/bin/env python3
# Compare the latents of two jobs (same request on two server configurations). usage: cmp_latents.py <a.safetensors> <b.safetensors>
import json, struct, sys
import numpy as np
def load(p):
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); out = {}
    for k, v in h.items():
        if k == "__metadata__" or v["dtype"] != "F32": continue
        s, e = v["data_offsets"]; f.seek(8 + n + s); out[k] = np.frombuffer(f.read(e - s), dtype=np.float32).reshape(v["shape"])
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
for k in sorted(a):
    if k not in b or a[k].shape != b[k].shape: print("%-8s differs in shape or is missing" % k); continue
    x, y = a[k].astype(np.float64), b[k].astype(np.float64); print("%-8s %-22s rel %.3e  max abs %.3e  cosine %.9f  rms %.4f" % (k, tuple(x.shape), np.linalg.norm(x - y) / np.linalg.norm(y), np.abs(x - y).max(), (x * y).sum() / np.linalg.norm(x) / np.linalg.norm(y), np.sqrt((y * y).mean())))
