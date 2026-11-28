---
id: C043
title: Our bf16 WMMA flash attention (with sink, LSE): v2 = 83.9 TFLOPS at the 540p shape, 1.75x torch SDPA; accuracy at bf16 level (rel 2.3e-3)
kind: conclusion
basis: experiment (GPU 0)
status: settled for v2; optimisation continues
date: 2026-11-28
depends_on: C039
---

engine/hip/attn/attn_bf16.hip (hipcc 7.2.4, gfx1201). WMMA lane layout verified by an on-GPU probe (A: m=l%16,k=(l/16)*8+i; B: n=l%16, same k; D: n=l%16, m=(l/16)*8+i).
Formulation: S^T = K*Q^T so each lane owns one query and 8 consecutive keys; P^T feeds O^T = V^T*P^T straight from registers (AMD RDNA4 WMMA guide 'swap A and B'); sink = initial running max with value 0.
v1 (V transposed into LDS per tile, 64 queries/WG): 34-37 TFLOPS, 275 ms at S=57651, 6 heads.
v2 (V^T precomputed in global [b][h][d][Spad], 128 queries/WG over 8 waves, next K/V^T tile prefetched into registers): 74.9 TFLOPS at S=4096 B=2; 83.9 TFLOPS / 121.7 ms at S=57651 (540p, one CFG sequence, 6 heads); 217 VGPRs, no spills, 35 KB LDS. V transpose 0.57 ms per call (to be fused into the QKV epilogue).
vs fp32 reference: rel 2.27e-3, max abs 5.3e-4 (torch SDPA 2.3e-3). References: torch SDPA ~48 TFLOPS, ck INT8 ~168 TOPS-eq (C039).
Still 44% of bf16 peak; next: INT8 Q*K^T (2x rate) + FP8 P*V (2x rate) variant, then bf16 tuning (lazy rescale, LDS layout, larger key blocks).
