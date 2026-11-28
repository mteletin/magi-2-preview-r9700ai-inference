"""Per-step time and per-GPU memory for MAGI-2 on 4x R9700, TP4 by heads + sequence-parallel streams + batched CFG.
Inputs MEASURED on this box (C036-C038, E7): INT8 linear ~170 TOPS-eq/GPU (ck, end to end), bf16 GEMM ~115 TFLOPS/GPU,
attention per GPU: ck INT8 ~165 TOPS-eq, torch SDPA bf16 ~48 TFLOPS; ring P2P ~24 GB/s busbw; H2D 15 GB/s/GPU with all 4.
Everything else is REASONING (expert efficiency assumed 70% of the dense INT8 rate; comm overlapped up to compute)."""
G = 4
def tokens(w, h, sec=10.0):
    T = (round(sec * 25) - 1) // 8 + 1; return T * (w // 16) * (h // 16) + 250
def step(w, h, attn="int8", lin="int8", stream=False, text=(57, 429)):
    S = [tokens(w, h) + t for t in text]; tot = sum(S)
    att = sum(3072 * s * s for s in S) * 40 / ({"int8": 165e12, "bf16": 48e12, "ours": 250e12}[attn])       # 3072*S^2 = 4*6 heads*128*S^2 per GPU (E7 rates are per GPU)
    dense_mac = (37.7e6 * 40 + (18.9e6 + 23.6e6) * 36 + 75.5e6 * 4) * tot; exp_mac = 70.8e6 * 36 * tot
    rate = {"int8": 170e12, "bf16": 115e12}[lin]
    lin_t = 2 * dense_mac / G / rate + 2 * exp_mac / G / (rate * 0.7)
    # per layer: 2 all-gathers (int8 if lin int8: activations are quantised for W8A8 anyway) + 2 reduce-scatters (bf16), each moving 3/4 of the tensor per GPU
    comm = 40 * 2 * 0.75 * tot * 3072 * ((1 if lin == "int8" else 2) + 2) / 24e9
    h2d = 110e9 / G / 15e9 if stream else 0.0                # every expert byte streamed once per step
    compute = att + lin_t
    t = max(compute, comm, h2d) + 0.1 * compute               # overlap model: the longest resource wins, +10% for mhc/norms/etc
    # memory per GPU (GB): weights resident or streamed (dense 1.4 + double buffer 2x0.76), activations (SP streams + transients)
    weights = 28.9 if not stream else 1.4 + 1.6
    act = tot * (12288 * 2 / G + 3072 * 2 + 768 * 3 * 2 + 768 * 2 * 2 + 3072 * 2) / 1e9 + 0.8
    return dict(S=S, att=att, lin=lin_t, comm=comm, h2d=h2d, step=t, clip_min=100 * t / 60, mem=weights + act, act=act)
print(f"{'config':52s} {'tokens/seq':>10s} {'attn s':>7s} {'lin s':>6s} {'comm s':>7s} {'h2d s':>6s} {'step s':>7s} {'100 steps':>10s} {'GB/GPU':>7s}")
for name, w, h in (("272p 448x256", 448, 256), ("540p 896x512 (official preview)", 896, 512), ("720p 1280x720 (off-distribution)", 1280, 720)):
    for attn, lin, st in (("bf16", "bf16", False), ("int8", "int8", False), ("int8", "int8", True), ("ours", "int8", True)):
        r = step(w, h, attn, lin, st); lab = f"{name} | attn {attn} lin {lin} {'stream' if st else 'resident'}"
        print(f"{lab:52s} {r['S'][0]:10d} {r['att']:7.2f} {r['lin']:6.2f} {r['comm']:7.2f} {r['h2d']:6.2f} {r['step']:7.2f} {r['clip_min']:8.1f} m {r['mem']:7.1f}")
# refiner (5 steps, CFG 2 -> 10 forwards), 1088x1920, 32 latent frames assumed, windowed attention ~16.7k keys per video query
S = 63 * 68 * 120  # 2T-1 latent frames (C042)
lin = 2 * 5.6e9 * S * 2 * 5 / G / 170e12; att = 4 * S * 16.7e3 * 128 * 32 * 30 * 2 * 5 / G / 165e12
print(f"\nrefiner 1088x1920 (63 latent frames, {S} video tokens): linear {lin:.0f} s + windowed attention {att:.0f} s ~= {(lin+att)/60:.1f} min for 5 steps x CFG")
