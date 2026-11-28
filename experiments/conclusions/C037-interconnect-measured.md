---
id: C037
title: Interconnect: H2D 28 GB/s per card but 60 GB/s total for 4; P2P 26.5-27.5 GB/s per link, ring of 4 concurrent copies 98 GB/s; cross-root-complex pairs limited; RCCL all-reduce busbw ~18 GB/s
kind: conclusion
basis: experiment (GPU)
status: settled
date: 2026-11-28
depends_on: C010
---

results/gpu_e0_e2_e8.txt, gpu_e8b.txt, gpu_e8c.txt, gpu_e8d.txt.
Host->GPU pinned: 28.0 GB/s per card alone, D2H 27.7; all 4 concurrently 60 GB/s aggregate (15 per card) -> streaming weights from RAM to all cards at once is host-limited (refines A005).
P2P (one stream per source device): single 26.5-27.5 GB/s any pair; ring 0->1->2->3->0 all concurrent 98.4 GB/s aggregate; bidirectional 0<->1 42 GB/s; pairs 0<->1 + 2<->3 87.5 GB/s; cross pairs 0<->2 + 1<->3 48 GB/s; all 12 directed pairs 44 GB/s. GPUs 0,1 share root complex 00; 2,3 share 40 (C010): traffic crossing the IO-die quadrants in both directions is the bottleneck.
RCCL all-reduce bf16 x4: 1 MB 0.29 ms, 8 MB 0.71 ms, 32 MB 4.8 ms, 128 MB 11.5 ms, 256 MB 22.2 ms (busbw ~18 GB/s at large sizes; dip at 32 MB). A unidirectional P2P ring could reach ~24 GB/s busbw.
A host-staged ring step reached 69 GB/s aggregate PCIe traffic.
(First E8b attempt with all copies on the default stream gave 6.9 GB/s: a measurement artefact, superseded.)
