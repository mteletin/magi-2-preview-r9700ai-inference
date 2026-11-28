---
id: C048
title: Our W8A8 ConvRot linear v1: bit-exact GEMM, WMMA-based rotation 5-8x cheaper than the library's prep; end to end ahead of comfy-kitchen at M=4096 (up to 1.5x), 3-15% behind at M=32768 (core 175-195 vs 212-242 TOPS)
kind: conclusion
basis: experiment (GPU 0, real layer weights, random bf16 activations)
status: settled for v1; core tuning open
date: 2026-11-28
depends_on: C038
---

engine/hip/gemm/gemm_i8_k.hpp, gemm_i8.hip; results/gpu_gemm_i8_v1.txt, gpu_e2b_ck_split.txt, gemm_i8_v1_2x4_8x4.s.
rotq8: H256 = H16 (x) H16 applied as two 16x16x16 bf16 WMMAs per 256-group (R = H16.G.H16), row absmax in registers, INT8 codes stored transposed inside each group (weights permuted once at load). 0.034-0.053 ms per 4096 rows x 3072 (ck prep+rest 0.24-0.27 ms); 0.51 ms per 32768 rows (memory-bound: ~300 MB touched; ck 1.25-1.49 ms); K=8192: 0.19 / 1.34 ms (ck 0.46 / 2.35). 4.8% of codes differ by 1 from the fp32 rotation (bf16 intermediate); end-to-end error unchanged: 0.874-0.927% (ck 0.88-0.94%).
gemm_i8 (C^T = W.X^T, 256x256x64 blocks, 2x4 accumulators per wave, register prefetch): 0 mismatches vs exact integer reference; core 175-195 TOPS (ck core 200-242).
Totals ms (ours / ck): qkv 9216x3072 M=4096 1.320 / 1.306, M=32768 11.13 / 10.08; proj 3072x3072 0.450 / 0.622, 4.61 / 4.29; shared fc1 2560x3072 0.376 / 0.583, 3.52 / 3.45; dense down 3072x8192 1.311 / 1.371, 10.77 / 9.18.
Core tuning tried, no gain (all 171-188 TOPS): tile shapes 2x4 / 4x4 / 2x8, 16 or 32 waves, 128/256/512-row blocks, issuing all LDS fragment loads first, double LDS buffer with one barrier per K-block. At the measured ~2.3 GHz the hardware peak is ~300 TOPS (64 CU x 2048 ops/clk), so ours is ~60% and ck ~75% of that.
Next: profile the inner loop (rocprofv3 PC sampling), tiled operand layouts (contiguous 16 KB tiles), then the grouped expert kernel on the same primitives.
