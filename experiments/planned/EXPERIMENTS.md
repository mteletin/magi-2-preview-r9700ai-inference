# Planned experiments (none run yet)
All GPU experiments need Strata (DeepSeek) stopped; each window is confirmed with the operator first.
| ID | What | Tests | Needs GPU |
|---|---|---|---|
| E1 | build comfy-kitchen HIP for gfx1201 in isolated env; run its own tests | S007, C004 | yes |
| E1b | run fork Triton MoE kernel: compile + correctness vs reference | S007 | yes |
| E2 | GEMM microbench BF16/INT8/W4A8/W4A4 at MAGI-2 shapes, M=1k..40k | S001, A004 | yes |
| E3 | numerics: int8_linear vs BF16 dequant on real weights | S004 | yes |
| E4 | one MoE layer forward, 3072 experts top-6: time + memory | C003, C008 | yes |
| E5 | clocks / power / thermals under load | - | yes |
| E7 | attention bench S=15k/39k/116k, SDPA/aotriton vs HIP sage-int8 | S003, C007 | yes |
| E8 | host->GPU and GPU<->GPU bandwidth, 4 GPUs concurrent (RCCL) | S002, A005 | yes |
| E9 | streamed expert layer overlapped with compute | S002 | yes |
| P1 | CPU: 4-bit weight error / sensitivity per layer, then output error with real activations | S004 | no |
| P2 | CPU: read sampler/CFG, attention backend, TP/PP code | S005, S006, A001, A002 | no |
