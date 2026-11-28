# E8b (fixed sync): device->device copy matrix incl. simultaneous pairs. E8c: RCCL all-reduce (torch.distributed nccl) bandwidth.
import os, time, torch, torch.distributed as dist
def p2p_matrix():
    n = torch.cuda.device_count(); S = 256 << 20; src = [torch.empty(S, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
    def timed(pairs, reps=5):
        dsts = {(i, j): torch.empty(S, dtype=torch.uint8, device=f"cuda:{j}") for i, j in pairs}
        for _ in range(2):
            for (i, j) in pairs: dsts[(i, j)].copy_(src[i], non_blocking=True)
        for k in range(n): torch.cuda.synchronize(k)
        t = time.perf_counter()
        for _ in range(reps):
            for (i, j) in pairs: dsts[(i, j)].copy_(src[i], non_blocking=True)
        for k in range(n): torch.cuda.synchronize(k)
        return S * reps / (time.perf_counter() - t) / 1e9
    for i in range(n): print(f" E8b gpu{i} -> " + " ".join(f"{timed([(i, j)]):6.1f}" if i != j else "   -  " for j in range(n)) + "  GB/s", flush=True)
    print(f" E8b ring 0->1->2->3->0 all at once: {timed([(0,1),(1,2),(2,3),(3,0)]):.1f} GB/s aggregate", flush=True)
    print(f" E8b pairs 0<->1 and 2<->3 at once (same root complex): {timed([(0,1),(1,0),(2,3),(3,2)]):.1f} GB/s aggregate", flush=True)
    print(f" E8b pairs 0<->2 and 1<->3 at once (cross root complex): {timed([(0,2),(2,0),(1,3),(3,1)]):.1f} GB/s aggregate", flush=True)
if __name__ == "__main__" and os.environ.get("RANK") is None:
    p2p_matrix()
else:
    rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"]); torch.cuda.set_device(rank); dist.init_process_group("nccl")
    for mb in (1, 8, 32, 128, 256):
        x = torch.ones(mb * (1 << 20) // 2, dtype=torch.bfloat16, device="cuda")
        for _ in range(3): dist.all_reduce(x)
        torch.cuda.synchronize(); t = time.perf_counter(); R = 10
        for _ in range(R): dist.all_reduce(x)
        torch.cuda.synchronize(); el = (time.perf_counter() - t) / R
        if rank == 0: print(f" E8c RCCL all-reduce {mb:4d} MB bf16 x{world}: {el*1e3:7.2f} ms  algbw {mb*(1<<20)/el/1e9:5.1f} GB/s  busbw {mb*(1<<20)/el/1e9*2*(world-1)/world:5.1f} GB/s", flush=True)
    dist.destroy_process_group()
