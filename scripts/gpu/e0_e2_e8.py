# GPU window A, first pass (torch 2.9.1 + ROCm 7.2.4 in magi2-dev72). E0 inventory, E8a host<->device, E8b peer copies, E2-lite GEMMs.
import time, torch, threading
def t_sync(fn, reps=10, dev=None):
    for _ in range(2): fn()
    torch.cuda.synchronize(dev); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(dev); return (time.perf_counter() - t) / reps
n = torch.cuda.device_count(); print("torch", torch.__version__, "hip", torch.version.hip, "devices", n)
for i in range(n):
    p = torch.cuda.get_device_properties(i); f, tot = torch.cuda.mem_get_info(i)
    print(f" gpu{i} {p.name} {p.gcnArchName} CUs {p.multi_processor_count} total {tot/2**30:.2f} GiB free {f/2**30:.2f} GiB")
print(" peer access:", [[int(torch.cuda.can_device_access_peer(i, j)) if i != j else '-' for j in range(n)] for i in range(n)])
# E8a: pinned host -> device and device -> host, 1 GiB, single and all 4 concurrently
SZ = 1 << 30; host = [torch.empty(SZ, dtype=torch.uint8).pin_memory() for _ in range(n)]; dev = [torch.empty(SZ, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
for i in range(n):
    h2d = t_sync(lambda: dev[i].copy_(host[i], non_blocking=True), 5, i); d2h = t_sync(lambda: host[i].copy_(dev[i], non_blocking=True), 5, i)
    print(f" E8a gpu{i}: H2D {SZ/h2d/1e9:5.1f} GB/s  D2H {SZ/d2h/1e9:5.1f} GB/s")
def all_h2d():
    ths = [threading.Thread(target=lambda i=i: (dev[i].copy_(host[i], non_blocking=True), torch.cuda.synchronize(i))) for i in range(n)]
    [t.start() for t in ths]; [t.join() for t in ths]
all_h2d(); t = time.perf_counter(); [all_h2d() for _ in range(3)]; el = (time.perf_counter() - t) / 3
print(f" E8a all 4 concurrent H2D: {n*SZ/el/1e9:5.1f} GB/s aggregate ({SZ/el/1e9:.1f} per GPU)")
# E8b: device -> device copies (P2P if enabled by the runtime, else staged)
src = [torch.empty(256 << 20, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
for i in range(n):
    row = []
    for j in range(n):
        if i == j: row.append("   -  "); continue
        dst = torch.empty_like(src[i], device=f"cuda:{j}"); el = t_sync(lambda: dst.copy_(src[i]), 5); row.append(f"{(256<<20)/el/1e9:6.1f}")
    print(f" E8b gpu{i} -> " + " ".join(row) + "  GB/s")
del host, dev, src; torch.cuda.empty_cache()
# E2-lite on gpu0: bf16 matmul (hipBLASLt/rocBLAS via torch), int8 _int_mm, fp32
torch.cuda.set_device(0)
for (M, N, K) in [(4096, 9216, 3072), (16384, 9216, 3072), (16384, 3072, 3072), (16384, 3072, 8192), (8192, 1280, 256)]:
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    tb = t_sync(lambda: a @ b); line = f" E2 {M}x{N}x{K}: bf16 {2*M*N*K/tb/1e12:6.1f} TFLOPS"
    try:
        ai = torch.randint(-128, 127, (M, K), device="cuda", dtype=torch.int8); bi = torch.randint(-128, 127, (K, N), device="cuda", dtype=torch.int8)
        ref = (ai[:64].float() @ bi.float()); out = torch._int_mm(ai, bi); ok = torch.equal(out[:64].float(), ref)
        ti = t_sync(lambda: torch._int_mm(ai, bi)); line += f" | int8 _int_mm {2*M*N*K/ti/1e12:6.1f} TOPS ({'exact' if ok else 'MISMATCH'})"
    except Exception as e: line += f" | int8 _int_mm FAILED: {str(e)[:80]}"
    af = a.float(); bf = b.float(); tf = t_sync(lambda: af @ bf, 3); line += f" | fp32 {2*M*N*K/tf/1e12:5.1f} TFLOPS"
    print(line, flush=True)
