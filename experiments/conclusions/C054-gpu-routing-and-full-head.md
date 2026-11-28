---
id: C054
title: MoE routing runs on the GPU with decisions identical to the fp32 reference; a complete head (router, top-6, grouping, quantise, fused experts, scatter) takes 6.99 ms at the 540p sequence length with no host round trip
kind: conclusion
basis: experiment (GPU 0; real router + expert weights layers 20/5; random bf16 activations)
status: settled
date: 2026-11-28
depends_on: C052
---

engine/hip/gemm/route_k.hpp (router_scores, topk, route_prefix, route_place), harness moe_layer.hip; results/gpu_moe_layer.txt.
Router weights are stored fp32 and are NOT bf16 values (0% exact), so they are split into hi+mid+lo bf16 parts and accumulated by bf16 WMMA in one fp32 accumulator (exact products). Top-6 = six rounds of lane-local max + cross-lane reduction per token; histogram by atomics; a 256-thread prefix kernel builds the tile table; placement by atomic slot counters. The fused expert kernel is launched on an upper-bound grid (unused tiles exit), so nothing is read back to the host.
T=57651: router 0.29 ms, top-6 0.14 ms, grouping 0.09 ms, quantise x 0.08 ms, fused experts 6.04 ms, scatter 0.35 ms: 6.99 ms per head.
Checks: 0 of 4096 rows differ from the host fp32 routing reference (max probability difference 4.8e-7); tables consistent (345,906 routed rows, 0 inconsistent entries); output with GPU-built tables == output with host-built tables (0 mismatches of 14.8M values); end to end 0.81% vs the fp32-activation reference.
With the real router on RANDOM inputs the load is very uneven (0 to 16,203 rows per expert, mean 1,351); the fused kernel's time is unaffected (6.0 ms). Real routing statistics still to be measured on real activations.
