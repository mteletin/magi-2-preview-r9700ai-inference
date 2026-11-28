---
id: C051
title: Our routed-expert W8A8 pipeline: 6.8-7.6 ms per MoE head at the 540p sequence length (89-100 TOPS-eq), ~50x faster than the fork's Triton kernel on gfx1201 (364 ms); down stage bit-exact, end to end 0.86-0.90% vs fp32
kind: conclusion
basis: experiment (GPU 0; real expert weights of layers 20 and 5; random bf16 activations; synthetic routing, 6 distinct experts per token, skewed)
status: settled for v1; memory traffic is the next target
date: 2026-11-28
depends_on: C050 C003
---

engine/hip/gemm/moe_i8_k.hpp, moe_i8.hip; results/gpu_moe_i8_v1.txt, gpu_e4_fork_moe.txt; baseline script scripts/gpu/e4_fork_moe.py.
Pipeline per head: rotq8 on the 256-wide slice (once per token) -> moe_gu: grouped GEMM over (expert, 128-row tile), rows gathered by index, gate/up weights interleaved so SwiGLU7 runs in the epilogue -> hid bf16 -> rotq8 (5 groups, tiled output) -> moe_dn grouped GEMM (x sh x sd x route probability) -> scatter-add of the 6 rows per token.
T=57651 tokens, one head (345,906 routed rows, 5.2% tile padding): quantise x 0.08 ms; gate/up+SwiGLU 3.53 ms (128 TOPS); rotate+quantise hid 2.37 ms; down 1.28 ms (177 TOPS); scatter 0.35 ms; total 7.61 ms = 89 TOPS-eq. Running the three expert stages per chunk of 128 tiles (hid chunk 42 MB stays in cache): 6.78 ms = 100 TOPS-eq. T=14643: 2.2 ms; T=4915: 1.1 ms.
Checks: gate/up+SwiGLU vs host emulation 1.6e-3 (bf16 output rounding + hardware exp2); down: 0 mismatches vs exact integer reference; end to end vs fp32-activation reference 0.857-0.903%.
Baseline: fork _flash_mh_moe_int8_views (Triton, weight-only int8 with bf16 hi/lo activations) on the same card and shape: 363.8 ms per head (1.9 TOPS-eq), error 0.38% vs fp32. It runs correctly on gfx1201 (S007 answered) but evidently without matrix-core code generation.
Bottleneck now: memory traffic of the intermediate (hid 930 MB written + read, hq 464 MB written + read per head) at ~600-700 GB/s; a fused per-tile pipeline needs per-(row, 256-group) activation scales (changes W8A8 numerics slightly, likely for the better) - designed, not built.
Per-GPU cost in the TP4 layout (3 heads, 2 CFG sequences, 36 layers): ~1.5 s per 540p step for the routed experts.
