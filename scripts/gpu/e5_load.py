# E5: sustained bf16 GEMM load on all 4 GPUs for ~40 s (clocks/power sampled outside).
import time, torch, threading
def load(i):
    torch.cuda.set_device(i); a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    t = time.time(); k = 0
    while time.time() - t < 40: c = a @ b; k += 1; torch.cuda.synchronize() if k % 20 == 0 else None
    torch.cuda.synchronize(); print(f" gpu{i}: {2*8192**3*k/(time.time()-t)/1e12:.1f} TFLOPS sustained", flush=True)
ths = [threading.Thread(target=load, args=(i,)) for i in range(4)]; [t.start() for t in ths]; [t.join() for t in ths]
