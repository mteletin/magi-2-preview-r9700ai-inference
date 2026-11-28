---
id: C052
title: Fused routed-expert kernel (everything on-chip per 64-row tile): 6.53 ms per head at the 540p sequence length (104 TOPS-eq), 14% faster than the staged pipeline, no multi-GB intermediates, error 0.85% vs fp32
kind: conclusion
basis: experiment (GPU 0; real expert weights layer 20 head 0; random bf16 activations; synthetic routing)
status: settled for v1 of the fused kernel
date: 2026-11-28
depends_on: C051
---

engine/hip/gemm/moe_i8_k.hpp (namespace moe8f, moe_fused), harness moe_i8.hip; results/gpu_moe_fused.txt; profile results/pcsamp_moe/.
One workgroup = (expert, 64-row tile), 8 waves, 2x4 accumulator tiles. Per 256-wide hidden group: two gate/up GEMM passes with SwiGLU7 epilogue -> hid as f16 in LDS; rotation H16.G.H16 with two f16 WMMAs per (row, group); INT8 quantisation with a per-(row, group) scale, in place; down GEMM from LDS codes; int32 partials folded into fp32 accumulators. LDS 56.6 KB, 212 VGPRs, no spills (after keeping the k-step loops rolled).
T=57651: 6.53 ms per head (staged v1: 7.63 ms; v1 chunked: 6.79 ms). T=14643: 1.67 ms (v1 2.18). T=4915: 0.83 ms (v1 1.19).
Error vs fp32-activation reference 0.83-0.85% (v1 0.90%: per-(row, group) scales and f16 hid are slightly finer); fused vs v1 0.60-0.61%.
Scratch memory per head-sequence: only y (0.18 GB) instead of hid 0.93 GB + hq 0.46 GB + y.
Profile by source line (wave-time shares): gate/up K-loops ~31%, down K-loops ~16%, SwiGLU epilogue ~14%, rotation + quantisation ~24% (cross-lane max via ds_bpermute shuffles and the pack sequence; the hardware u8 pack already saved 2%), staging/setup ~8%, final scaling ~5%. The GEMM loops are under half of the kernel: the small K (256) makes per-element work (SwiGLU, rotation, quantisation) comparable to the matrix work.
Per-GPU cost in the TP4 layout (3 heads, 2 CFG sequences, 36 layers): ~1.4 s per 540p step.
Possible next steps: DPP-based max reduction, cheaper sigmoid, unrolled K-loops within the register budget, 4x4 tiles with 16 waves; an INT4 variant would only halve the ~47% that is GEMM loops.
