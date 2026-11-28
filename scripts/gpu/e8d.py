# E8d: concurrent P2P with one stream per source device (and per-device host threads); host-staged ring for comparison.
import time, torch, threading
n = 4; S = 256 << 20
src = [torch.ones(S, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
def run(pairs, reps=5):
    dst = {p: torch.empty(S, dtype=torch.uint8, device=f"cuda:{p[1]}") for p in pairs}; st = {p: torch.cuda.Stream(device=f"cuda:{p[0]}") for p in pairs}
    def worker(p):
        with torch.cuda.device(p[0]), torch.cuda.stream(st[p]):
            for _ in range(reps): dst[p].copy_(src[p[0]], non_blocking=True)
        st[p].synchronize()
    for p in pairs: worker(p)  # warm
    t = time.perf_counter(); ths = [threading.Thread(target=worker, args=(p,)) for p in pairs]; [x.start() for x in ths]; [x.join() for x in ths]
    return S * reps * len(pairs) / (time.perf_counter() - t) / 1e9
print(f" single 0->1: {run([(0,1)]):.1f} GB/s")
print(f" ring 0->1->2->3->0: {run([(0,1),(1,2),(2,3),(3,0)]):.1f} GB/s aggregate")
print(f" bidirectional 0<->1: {run([(0,1),(1,0)]):.1f} GB/s aggregate")
print(f" pairs 0<->1, 2<->3: {run([(0,1),(1,0),(2,3),(3,2)]):.1f} GB/s aggregate")
print(f" cross 0<->2, 1<->3: {run([(0,2),(2,0),(1,3),(3,1)]):.1f} GB/s aggregate")
print(f" all 12 directed pairs: {run([(i,j) for i in range(n) for j in range(n) if i!=j], 2):.1f} GB/s aggregate")
# host-staged: each GPU D2H into pinned buffer while next GPU H2D from the previous buffer (simulated ring step)
host = [torch.empty(S, dtype=torch.uint8).pin_memory() for _ in range(n)]
def staged(reps=3):
    sts = [torch.cuda.Stream(device=f"cuda:{i}") for i in range(n)]; dst = [torch.empty(S, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
    def w(i):
        with torch.cuda.device(i), torch.cuda.stream(sts[i]):
            for _ in range(reps): host[i].copy_(src[i], non_blocking=True); dst[i].copy_(host[(i - 1) % n], non_blocking=True)
        sts[i].synchronize()
    t = time.perf_counter(); ths = [threading.Thread(target=w, args=(i,)) for i in range(n)]; [x.start() for x in ths]; [x.join() for x in ths]
    return 2 * S * reps * n / (time.perf_counter() - t) / 1e9
print(f" host-staged ring step (D2H + H2D on all 4): {staged():.1f} GB/s aggregate PCIe traffic")
