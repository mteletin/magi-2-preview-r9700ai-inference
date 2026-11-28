---
id: C050
title: W8A8 linear v3 (tiled operands, 4x4 accumulator tile, LDS-only barrier): core 198-236 TOPS, end to end faster than comfy-kitchen in 7 of 8 cases (up to 1.7x), bit-exact
kind: conclusion
basis: experiment (GPU 0, real layer weights; rocprofv3 PC sampling used for diagnosis)
status: settled; this is the engine's dense linear
date: 2026-11-28
depends_on: C048
---

engine/hip/gemm/gemm_i8_k.hpp (gemm_i8_v3<4,4,4,4,0,0,1>, rotq8 with tiled output); results/gpu_gemm_i8_v3.txt, gpu_gemm_i8_v3_sw.txt, results/pcsamp/.
Diagnosis path: rocprofv3 host-trap PC sampling works on gfx1201 (ROCm 7.2.4; WMMA instructions themselves are never sampled, stalls show up at the next interruptible instruction). Findings: (1) __syncthreads() fences global memory (s_wait_loadcnt 0 + global_inv at every barrier) -> replaced by an LDS-only barrier (fence scope 'workgroup','local'): +2-3%; (2) row-strided operand reads touch ~4x the cache lines needed -> operands stored as contiguous tiles ([M/256][K/64][256][64], written directly by rotq8; weights tiled at load): no gain for the 2x4 tile, but with the 4x4 tile (0.5 LDS fragment loads per WMMA) 184 -> 199-203 TOPS; (3) N-blocks innermost in the grid (X tile shared by consecutive workgroups): +1-2% at large M.
Totals ms, ours / ck: M=4096: qkv 1.067 / 1.306, proj 0.394 / 0.622, shared fc1 0.345 / 0.583, dense down 1.083 / 1.371. M=32768: 9.79 / 10.08, 3.50 / 4.29, 2.99 / 3.45, 9.38 / 9.18.
At the 540p sequence length (M=57651): core 200-212 TOPS; qkv 16.97 ms, proj 6.33 ms, shared fc1 5.38 ms, dense down 16.09 ms per GPU-sequence (before TP4 sharding, which divides N or K by 4).
0 mismatches vs the exact integer reference in every configuration; end-to-end error 0.874-0.927% (W8A8 quantisation).
Remaining headroom: ~65-70% of the ~300 TOPS peak at 2.3 GHz; rotq8 is memory-bound at large M (0.9 ms per 57.6k x 3072) and disappears when fused into the producer's epilogue.
