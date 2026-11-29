---
id: C069
title: Native video decoder on the four cards: as accurate as the fork's production path (0.07 of an 8-bit level from it, 0.17 from fp32, like the fork itself), 249 frames at 1080p in 12.7 s instead of 136-176 s and 125 frames at 540p in 1.9 s instead of 20-24 s; the 1080p gear drops from 351 s to 193 s
kind: conclusion
basis: experiment (fork's decoder in bf16 on a GPU and in fp32 on the CPU as oracles; CPU reference; GPU kernels stage by stage; whole clips; live server)
status: settled for what was measured; kernel tuning and a finer split than whole chunks are open
date: 2026-11-29
depends_on: C068 C067 C050
---

Code: engine/ref/include/mref/turbo_vae.hpp (CPU reference), engine/ref/tools/vdec_validate.cpp, engine/hip/vdec/vdec_k.hpp (kernels), engine/hip/rt/vdec.hpp (decoder), rt/vdec_test.hip, oracle/oracle_turbo_decode.py, scripts/gpu/{vdec_compare.py, decode_native.sh}, oracle/mux_rgb.py, server: engine/server/magi2d.hip (stage 6) + vae_worker.py (op "mux").
Raw: results/vdec_cpu_check.txt, gpu_vdec_validate.txt, gpu_vdec_first.txt, gpu_vdec_vs_fork_540p.txt, server_vdec_timings.txt.

## What the decoder is (read from the fork's turbo_vae.py and the checkpoint)
- vae/magi2_turbo_vae.safetensors: 80 fp32 tensors, 428 MB. The fork casts them to bf16 and decodes in bf16; that is the production arithmetic.
- conv_in 48->512; 3 residual blocks at 512; up0: time x2 + space x2, 3 blocks at 512; up1: block 512->256, time x2 + space x2, 2 blocks at 256; up2: block 256->128, space x2, 2 blocks at 128; up3: block 128->64, 2 blocks at 64; RMS + SiLU; conv_out 64->12; 2x2 unpatchify. All convolutions 3x3x3 (plus 1x1x1 shortcuts, 3x1x1 time-doubling, 3x3 after the nearest upsampling), zero padding in space, edge-frame repetition in time.
- A clip is decoded in chunks of 7 latent frames with one context frame on each side; chunks are independent. 10 s: 5 chunks at 540p (32 latent frames), 9 at 1080p (63).
- One chunk at 1080p is 1.27e14 multiply-adds (C068 guessed 2.5e14 for the whole clip; the real figure for 9 chunks is 1.14e15), three quarters of it in the residual blocks at 512 ch / 136x240, 256 ch / 272x480 and 128 ch / 544x960.

## Oracles and the CPU reference (latent crop 16x8x12 of a real 100-step clip: 3 chunks, 61 frames of 192x128)
- The fork's production run (bf16, GPU) against its own fp32 run on the CPU: 0.19 % relative, as 8-bit pixels 0.172 levels mean, max 3, 17.1 % of values differ. This is the reference's own deviation.
- mref/turbo_vae.hpp, fp32 mode against the fork's fp32 run: every stage within 4.4e-6, frames 8.1e-7; decoder input from the model latent bit-identical; 8-bit conversion rule 0 mismatches.
- mref/turbo_vae.hpp, bf16 mode (weights rounded, one rounding per operation) against the production run: 0.17 % relative, 0.062 levels, max 3; against fp32 0.19 %.

## GPU decoder
- One kernel family: direct convolution on the bf16 matrix cores, no im2col buffer. A workgroup owns 128 or 256 consecutive output positions along x and 16-256 output channels; per (dt, dy, 64-channel block) it loads the row segment (+2 positions) into LDS once and the three dx taps read it shifted, each against its weight tile. Variants as arguments: read through a nearest 2x upsampling, write two interleaved frames (time doubling), add the residual in the epilogue (in place).
- norm + activation is a separate pass (in place for the second one of a block); unpatchify + 8-bit on the device.
- Cards take consecutive chunks; nothing moves between cards. Weights resident: 0.21 GB per card.
- Checks: every stage of every chunk against both oracle runs (worst stage 0.84 % vs the production run, conv_out 0.18 % vs production and 0.19 % vs fp32). Frames: 0.067 levels mean vs production (max 4, 6.7 % of values), 0.172 vs fp32 (max 3): the same distance from fp32 as the fork's own run.
- Whole 540p clip (125 frames 896x512) against the fork's decode: PSNR 59.3 dB, mean 0.073 levels, 7.1 % of values differ, 0.022 % by more than 2.
- Short clips (1, 3, 7, 10 latent frames -> 1, 9, 25, 37 frames) agree with the CPU reference. On a noisy 10-step latent all bf16 implementations are further from fp32 (0.21 levels) and from each other (0.14) than on a clean one (0.16 / 0.06): content, not a path error.

## Speed (4 cards)
| clip | fork (PyTorch, one card) | ours | per card |
|---|---|---|---|
| 896x512, 125 frames | 14.1 s decode alone; 20-24 s as a job stage | 1.94 s | 1 or 2 chunks, 0.9-1.9 s |
| 1920x1088, 249 frames | 136-138 s (must tile; 176 s inside the server) | 12.7 s | 2 chunks 8.1-8.6 s, 3 chunks 12.2 s |
- About 4.1 s per 1080p chunk = 31e12 multiply-adds per second per card (62 TFLOPS), the same in every channel class. Peak device memory 14.4 GB per card at 1080p (three 128-channel tensors at 544x960 x 36 frames), 3.2 GB at 540p.
- Stage shares at 1080p: convolutions to 512 / 256 / 128 / 64 channels 22 / 29 / 30 / 13 %, norm + activation 7 %.
- The 1080p time is the card that has three chunks. Chunks cannot be split without changing the result (a spatial band needs a 15-latent-pixel halo), so a better balance needs two cards sharing one chunk with a one-row exchange per convolution (not built), or faster kernels (no register prefetch, no fused norm yet: at 35 % of the bf16 peak against 55 % for our INT8 GEMM).

## Through the server (magi2d 0.4)
- Stage 6 of a job: frames from our decoder -> raw RGB in /dev/shm -> side-process decodes the audio and writes the MP4 (op "mux"). The fork's decoder stays as a fallback (--video-decoder torch).
- Refining the full-size news clip from its latents: 193 s (text 2.7, refiner 171.8, decode 18.6 of which video 13.5) against 351 s. A 540p decode stage: 3.3 s (video 2.0) against 23.9 s.
- What is left in the decode stage: audio decode 2.4 s, H.264 encode 3.3 s at 1080p (both in the side-process).
