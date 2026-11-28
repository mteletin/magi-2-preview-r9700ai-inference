---
id: C056
title: Streaming each layer's expert weights from pinned RAM (755 MB per GPU per layer) costs nothing measurable at the 540p load on all 4 GPUs at once; the composite per-layer kernel time is ~182 ms per GPU
kind: conclusion
basis: experiment (4 GPUs concurrently, one host thread each; real kernels, random data)
status: settled for streaming vs compute; collectives traffic not yet included (G3)
date: 2026-11-28
depends_on: C045 C050 C052 C037
---

engine/rt/stream_test.hip; results/gpu_stream_test.txt.
Per layer and GPU (TP4 share of a CFG pair at 540p): INT8 attention 6 heads x 2 sequences x 57,651 tokens; fused routed experts 3 heads x 2 sequences reading their weights from the buffer that was streamed during the previous layer; 3 dense W8A8 GEMMs (2 x 57,651 rows, N=2304, K=3072). The next layer's 755 MB go host->device on a second stream (hipMemcpyAsync from hipHostMalloc memory) into the other of two device buffers.
1 GPU: 186.5 ms per layer without streaming, 185.5 ms with. 4 GPUs concurrently: 178-188 ms without, 180-185 ms with (-1.5% .. +1.2%, i.e. noise).
Needed rate is only ~4 GB/s per card (755 MB per ~185 ms) against 15 GB/s available with all four streaming (C037).
Consequences: S002 confirmed at 540p; INT8 experts need not be resident, so VRAM per GPU is dominated by activations (~4-7 GB) plus two 755 MB weight buffers; host RAM holds the 110 GB of expert banks pinned.
Composite kernel time: ~182 ms per layer per GPU -> ~7.3 s per denoising step for 40 layers, ~12 min per 100-step clip, BEFORE the pieces not in this test (mHC, norms, RoPE/quantisation prep, router, P2P collectives, adapters).
