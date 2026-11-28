"""Error vs speed vs capacity for MAGI-2 quantisation formats on 4x R9700.
Error columns: MEASURED on CPU (results/combo_probe_cpu.csv, real weights, synthetic activations).
Speed/capacity: REASONING ONLY (no GPU measurement). Assumptions, all flagged in experiments/assumptions:
 A002 one forward per step; A004 INT8 = r8 x BF16 peak (2.0 ideal / 1.5 pessimistic), INT4 = r4 (4.0 / 3.0);
 A005 PCIe 25 GB/s per GPU, streaming NOT overlapped with compute (pessimistic);
 A008 activations ~100 KB/token + 2 GB workspace per GPU; A009 4 GPUs perfectly parallel at 50% of BF16 peak;
 A010 low-bit -> INT8 decode adds 10% to expert GEMM time; dense linears W8A8 in every config (S006).
"""
import csv, sys
FL = {"272p": dict(S=15098, attn=112.0, exp=76.9, oth=45.6+25.6+20.5+9.1),
      "480p": dict(S=39162, attn=753.8, exp=199.6, oth=118.3+66.5+53.2+23.7),
      "720p": dict(S=115962, attn=6609.6, exp=591.0, oth=350.2+197.0+157.6+70.0)}   # TFLOP/forward (flops_model.txt)
EXP_PARAMS = 108.72e9; ROW_SCALES_GB = 1.25; NONEXP_GB = 115.55 - 109.97
VRAM_GB = 31.9 * 1.073741824 - 1.5; PCIE = 25.0; EFF_TFLOPS = 4 * 0.5 * 191.0
err = {}
for r in csv.DictReader(open("/root/magi2/results/combo_probe_cpu.csv")):
    if r["act_mode"] == "gauss": err[r["config"]] = (float(r["out_err_experts"]), float(r["out_err_dense"]))
# name, error key, expert bpw (codes + group scales), expert math, decode overhead
cfgs = [("Fork as coded: W8, BF16 hi/lo math", "W8A16 (fork experts, ref)", 8.0, "hilo", 0.0),
        ("W8A16 single BF16 pass", None, 8.0, "bf16", 0.0),
        ("W8A8 (INT8 math)", "W8A8", 8.0, "int8", 0.0),
        ("W6A8 g16", "W6A8 g16", 6.5, "int8", 0.10),
        ("W5A8 g16", "W5A8 g16", 5.5, "int8", 0.10),
        ("W4A8 g16", "W4A8 g16 (kitchen default)", 4.5, "int8", 0.10),
        ("W4A8 g32", "W4A8 g32", 4.25, "int8", 0.10),
        ("W3A8 g16", "W3A8 g16", 3.5, "int8", 0.10),
        ("W4A4 (native INT4 math)", "W4A4 (kitchen: act per-row)", 4.25, "int4", 0.0)]
def step_time(res, math, dec, r8, r4, attn_int8, total_gb):
    f = FL[res]; qk = f["attn"] / 2
    attn = (qk / r8 + qk) if attn_int8 else f["attn"]
    e = {"hilo": 2 * f["exp"], "bf16": f["exp"], "int8": f["exp"] / r8 * (1 + dec), "int4": f["exp"] / r4}[math]
    compute = (attn + e + f["oth"] / r8) / EFF_TFLOPS
    act = f["S"] * 100e3 / 1e9 + 2.0
    overflow = max(0.0, total_gb / 4 + act - VRAM_GB)
    return compute + overflow / PCIE, overflow
rows = []
for name, ek, bpw, math, dec in cfgs:
    total = EXP_PARAMS * bpw / 8 / 1e9 + ROW_SCALES_GB + NONEXP_GB
    e = err.get(ek, (0.0, 0.0)) if ek else None
    out = dict(name=name, bpw=bpw, total=total, gpu=total / 4, err=e)
    for res in FL:
        sp = []
        for r8, r4 in ((2.0, 4.0), (1.5, 3.0)):
            base, _ = step_time(res, "hilo", 0, r8, r4, False, 8.0 * EXP_PARAMS / 8 / 1e9 + ROW_SCALES_GB + NONEXP_GB)
            t, ov = step_time(res, math, dec, r8, r4, False, total)
            ti, _ = step_time(res, math, dec, r8, r4, True, total)
            sp.append((base / t, base / ti, ov, t))
        out[res] = sp
    rows.append(out)
def fmt_err(e): return "  0 (ref)" if e == (0.0, 0.0) else ("~0.1 (est)" if e is None else f"{e[0]:5.2f}")
print(f"{'config':38s} {'bpw':>5s} {'GB tot':>7s} {'GB/GPU':>6s} {'err %':>9s} | {'speedup 480p':>13s} {'w/ INT8 attn':>13s} | {'speedup 720p':>13s} {'w/ INT8 attn':>13s} | stream GB/GPU/step 480p,720p")
for o in rows:
    s4, s7 = o["480p"], o["720p"]
    print(f"{o['name']:38s} {o['bpw']:5.2f} {o['total']:7.1f} {o['gpu']:6.1f} {fmt_err(o['err']):>9s} | {s4[1][0]:5.2f}-{s4[0][0]:4.2f}x   {s4[1][1]:5.2f}-{s4[0][1]:4.2f}x   | {s7[1][0]:5.2f}-{s7[0][0]:4.2f}x   {s7[1][1]:5.2f}-{s7[0][1]:4.2f}x   | {s4[0][2]:4.1f}, {s7[0][2]:4.1f}")
print("\nabsolute modelled step time (s/forward, ideal rates, BF16 attention) for orientation only:")
for o in rows[:1] + rows[2:3] + rows[3:4]:
    print(f"  {o['name']:38s} 272p {o['272p'][0][3]:5.1f}s  480p {o['480p'][0][3]:5.1f}s  720p {o['720p'][0][3]:6.1f}s")
