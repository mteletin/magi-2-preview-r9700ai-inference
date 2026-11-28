# Library baseline for INT8 GEMM on CPU: torch._int_mm (oneDNN) and int8->fp32 matmul, same shapes as gemm_bench.
import time, torch
torch.set_num_threads(24)
print("torch", torch.__version__, "threads", torch.get_num_threads(), "mkldnn", torch.backends.mkldnn.is_available())
shapes = [(1024,3072,3072),(1024,1280,256),(1024,256,1280),(4096,1280,256),(2048,9216,3072)]
def best(f, reps=5):
    b = 1e30
    for _ in range(reps):
        t = time.perf_counter(); f(); b = min(b, (time.perf_counter()-t)*1e3)
    return b
for M,N,K in shapes:
    g = torch.Generator().manual_seed(1)
    A = torch.randint(-128,128,(M,K),dtype=torch.int8,generator=g); W = torch.randint(-128,128,(N,K),dtype=torch.int8,generator=g)
    Wt = W.t().contiguous()
    try:
        ref = (A.to(torch.int64) @ W.t().to(torch.int64)).to(torch.int32) if M*N*K < 3e9 else None
        c = torch._int_mm(A, Wt); t = best(lambda: torch._int_mm(A, Wt))
        ok = "bit-exact" if ref is not None and torch.equal(c, ref) else ("unchecked" if ref is None else "MISMATCH")
        print(f"{M:5d} x {N:5d} x {K:5d}  torch._int_mm {t:8.1f} ms  {2*M*N*K/(t*1e6):8.1f} GOPS  {ok}")
    except Exception as e:
        print(f"{M} x {N} x {K} torch._int_mm FAILED: {e}")
    Af, Wf = A.float(), W.float()
    t = best(lambda: Af @ Wf.t())
    print(f"{'':21s}  fp32 matmul   {t:8.1f} ms  {2*M*N*K/(t*1e6):8.1f} GFLOPS")
