---
id: C062
title: One forward split across the four R9700s (TP4, engine4.hpp) is bit-identical to the single-GPU engine and takes 5.5-5.6 s at 540p instead of 22 s; a 100-step clip drops from 38 min to about 18.5 min
kind: conclusion
basis: experiment (4 GPUs; bit-exact comparison of every layer state and of sampled latents; timing at 57,651 / 58,023 tokens with random latents)
status: settled for correctness; timing is per forward, the full-clip time is confirmed by the run recorded in the addendum
date: 2026-11-28
depends_on: C060 C058 C037
---

Code: engine/hip/rt/engine4.hpp, rt/tp4_test.hip, rt/gather_test.hip, rt/sample_gpu.hip (gpus "0,1,2,3"). Raw: results/gpu_tp4_validate_256x144.txt, results/gpu_tp4_bench_896x512.txt, results/gpu_gather_test.txt.

Design: every card owns a quarter of the token rows (stream state and all row-wise stages: hyper-connections, branch input + quantiser, gates, output projection, split, merge, shared experts, dense MLPs, adapters) and a quarter of the heads (6 attention heads with their QKV slice, 3 MoE heads with routing, fused experts and only their expert banks). Nothing is computed twice. Four exchanges per MoE layer, two per dense layer: all-gather of the INT8 branch-input codes; attention rows to row owners; expert-input columns to head owners; expert rows to row owners.

Correctness (256x144, random latents, both prompt layouts, 4,915 and 5,287 tokens): stream state after the pre-adapter and after each of the 40 layers, 0 mismatching values of 2.48e9 / 2.66e9; model output 0 mismatches. A 10-step sample gives latents identical to the one-GPU and two-GPU runs. The split is exact because every kernel is row-independent or head-independent and deterministic.

Transport (rt/gather_test.hip, all four ranks exchanging at once):
| method | into each rank |
|---|---|
| hipMemcpy DeviceToDevice or hipMemcpyPeer between cards | 4.9-5.1 GB/s |
| download to host memory, then upload from it (pageable or page-locked: same) | 12.5-12.8 GB/s |
So exchanges are host staged, one barrier per exchange. (C037's 26-27 GB/s per link was for a single pair or a ring through PyTorch; twelve directed pairs at once had already measured 44 GB/s aggregate there.)

Timing at 540p (896x512, 10 s), wall per forward: cond 5.49 s, uncond 5.59 s (single GPU: 22.0 s; two forwards = 11.1 s per step against 22.6 s with one GPU per guidance branch). 12.4 GB of device memory per card.
Stage timers of one cond forward, ms per rank (stages drained, so exchange figures include waiting for the slowest rank):
| stage | rank 0 | rank 1 | rank 2 | rank 3 |
|---|---|---|---|---|
| attention (own 6 heads) | 2702 | 2595 | 2551 | 2505 |
| routing + experts (own 3 MoE heads) | 709 | 692 | 680 | 680 |
| merge + shared + modality experts | 206 | 207 | 202 | 223 |
| QKV (own heads) | 188 | 192 | 187 | 199 |
| mHC step | 179 | 176 | 175 | 177 |
| branch input, projection, split, dense MLP, post | 260 | 263 | 254 | 289 |
| exchange: branch-input codes | 459 | 459 | 462 | 426 |
| exchange: attention rows | 266 | 370 | 423 | 466 |
| exchange: expert inputs | 291 | 286 | 298 | 264 |
| exchange: expert rows | 268 | 287 | 299 | 300 |
Kernels ~4.25 s per rank (single-GPU kernels 18.4 s / 4 = 4.6 s: no redundancy left), exchanges ~1.3 s (24%).

Two things learnt on the way:
- A stream made with hipStreamCreate is "blocking": it synchronises with the default stream, so the background expert upload was serialised with every kernel (forward 7.2 s). Created with hipStreamNonBlocking the upload is free again (5.5 s), as C056 had measured. This also applies to the single-GPU engine.
- With that fixed, keeping expert banks cached in spare VRAM (25 of 36 layers fit) or page-locking a host copy brings nothing (5.52 / 5.50 / 5.49 s with cache + pin / cache / neither). Both remain as switches in the code, off by default; device memory stays at 12.4 GB per card.

What is left in the forward: attention 46-49% of wall, exchanges 24%. Candidates: INT8 payloads for the two row exchanges (halves them), a ring of direct card-to-card copies, the attention kernel itself, and running the two guidance forwards interleaved so one sequence's exchange overlaps the other's attention.
