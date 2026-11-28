# Noise-floor reference for one forward: CPU reference with bf16 rounding (the official numerics) or CPU W8A8 emulation vs the CPU fp32
# forward, same input. Compare with the GPU engine's error against the same fp32 forward (results/gpu_forward_validate_*).
# usage: forward_floor.py <fp32 final.safetensors> <name=other final.safetensors> ...
import json, struct, sys, numpy as np
def load(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; out = {}
        for k in ("out.video", "out.audio", "in.video"):
            a, b = h[k]["data_offsets"]; f.seek(base + a); out[k] = np.frombuffer(f.read(b - a), dtype=np.float32).astype(np.float64)
    return out
ref = load(sys.argv[1])
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1); o = load(path); assert (o["in.video"] == ref["in.video"]).all()
    line = []
    for k in ("out.video", "out.audio"):
        a, b = o[k], ref[k]; line.append("%s rel err %6.3f %% cosine %.5f" % (k[4:], 100 * np.linalg.norm(a - b) / np.linalg.norm(b), a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    print(f"{name:28s} vs CPU fp32: " + " | ".join(line))
