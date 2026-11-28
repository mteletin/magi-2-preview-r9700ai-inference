---
id: C023
title: Weight bit-width barely changes speed; math precision and attention do. Best compromise: INT8 weights + INT8 math (+streaming), W6A8 as fallback
kind: conclusion
basis: reasoning (model scripts/tradeoff_model.py on C006 FLOPs + C022 errors + A002/A004/A005/A008/A009/A010)
status: revisit (A002 refuted: 2 forwards/step; relative results hold, absolute times x2) until GPU window (E2, E4, E7, E8, E9)
date: 2026-11-28
depends_on: C006 C022 A002 A004 A005 A008 A009 A010 S002
---

results/tradeoff_model.txt. Modelled speedup vs the fork as coded, ranges = pessimistic..ideal INT8 rate:
480p: W8A16 single pass 1.17x; W8A8 1.24-1.29x; W6/W5/W4/W3 A8 1.26-1.32x; W4A4 1.37-1.41x. Adding INT8 attention: +~0.15-0.3x on top (W8A8 1.41-1.59x).
720p: all A8 formats 1.10-1.14x (attention dominates); with INT8 attention 1.29-1.47x.
Why formats tie: W4/W5/W6 decode onto the int8 grid and run the SAME INT8 GEMM; they only save memory. INT8 weights do not fit with activations at 480p+ (28.9 GB/GPU of weights), so ~2 GB/GPU/step (480p) or ~10 GB (720p) must stream over PCIe: 0.08 s and 0.39 s per forward un-overlapped, 2-3% of the modelled step.
W4A4 buys ~+8% at 480p for ~17% per-layer error: poor trade.
Recommendation: 1) W8A8 with expert streaming (best quality, near-best speed); 2) W6A8 g16 if streaming disappoints (same speed, resident at 480p, 2.2% error); 3) 4-bit only to free VRAM for something else (fit on 2-3 GPUs, refiner co-resident, 720p+ fully resident). Speed work should target attention, dropping the hi/lo double pass, and placement (C007).
