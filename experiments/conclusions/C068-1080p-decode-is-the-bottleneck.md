---
id: C068
title: Decoding the refined clip with the fork's PyTorch turbo decoder takes 136-176 s and 20 GB on one card (it must tile, and tiles cost 1.9x the work); it is now the longest stage of the 1080p gear and the first candidate for native code
kind: conclusion
basis: experiment (one GPU, torch 2.9.1+rocm7.2.4, the refined barista latent 63x68x120) + reasoning for the estimate of a native decoder
status: settled for the measurements; the native estimate is a supposition until a kernel exists
date: 2026-11-29
depends_on: C067 C066
---

Measured (scripts/gpu/vae_decode_timing.py; raw: results/gpu_vae_decode_1080p_torch.txt):
| call | time | peak device memory |
|---|---|---|
| vae.decode (automatic): fails on the full frame, falls back to tiles | 137.6 s | - |
| decode_tiled, tiles 32x32 latent (512 px), overlap 8 | 135.9 s | 20.4 GB |
| decode_tiled, tiles 68x64, overlap 8 | out of memory (one 26 GB allocation) | - |
| decode_tiled, full frame, 16 latent frames at a time | out of memory (one 48.75 GB allocation) | - |
| the same decode inside the server (card also holds the preview engine: 9.8 GB) | 176.3 s | - |
At 540p the decode is 20-24 s for 125 frames.

Why it is slow there:
- The decoder already works in temporal chunks of 7 latent frames (+1 context frame each side), each chunk independent of the others. One chunk at 1920x1088 does not fit the card with this implementation, so the fork's wrapper falls back to 15 overlapping 512 px tiles: 15 x 32 x 32 = 15,360 latent positions decoded for a 68 x 120 = 8,160 frame, 1.9x the work.
- The memory is not the activations (the largest is 64 channels x 36 frames x 544 x 960 in bf16 = 2.4 GB): single allocations of 26-49 GB point at the convolution workspace and the fp32 temporaries of the norm (x.float(), its square, the product).
- In the server the card that decodes also holds 9.8 GB of the preview engine, so even the 512 px tiles do not fit at first try.

Size of the job itself (reasoning from the decoder's shape: 3x3x3 convolutions, 512 -> 256 -> 128 -> 64 channels, 2-3 residual blocks per level): about 2.5e14 multiply-adds for 249 frames at 1080p. At the bf16 matrix-core rates we measure on these cards (85-120 TFLOPS per card for dense products) that is seconds of compute per card, not minutes, even at a fraction of GEMM efficiency; the nine temporal chunks can also go to four cards at once.

Consequence: a native decoder (direct convolution on the matrix cores, norm and activation fused, chunks across the four cards) is the largest single speed-up left in the pipeline (1080p gear: 172 s refiner + 176 s decode; 540p gear: 24 s of 16 min), and it removes PyTorch from every job's path. Not built; first item of the dependency work (docs/dependencies.md).
Not pursued: running four PyTorch workers on tile subsets (about 3x faster decode for new Python code that the native decoder would replace).
