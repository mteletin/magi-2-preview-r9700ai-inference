---
id: C067
title: The 1080p refiner runs on our engine: split by position across the four cards (each card owns a run of attention blocks, borders exchanged per layer), 0.8% from the fp32 reference, bit-identical on 1, 2 and 4 cards; 15.8-16.4 s per forward at 1080p, about 165 s for the 5 guided steps; the cards' thermal limit, not the split, now sets the speed
kind: conclusion
basis: experiment (CPU reference against the fork's own code; GPU engine against the CPU reference; four GPUs at 1080p; live server) + established fact for the pipeline rules (fork and SandAI source, cached)
status: settled for what was measured; the full "sample at 540p + refine" job was tested through the server at a small size only (each stage also at full size)
date: 2026-11-29
depends_on: C040 C042 C050 C059 C063 C066
---

Code: engine/ref/include/mref/refiner.hpp (CPU reference), engine/ref/tools/refiner_validate.cpp, engine/hip/refiner/refiner_k.hpp (kernels), engine/hip/rt/refiner.hpp (engine), rt/refine.hpp (sampling stage), rt/refiner_test.hip, rt/refine_gpu.hip, oracle/oracle_refiner_forward.py.
Raw: results/refiner_cpu_check.txt, gpu_refiner_fork_vs_ours_960x544.txt, gpu_refiner_validate_final.txt, gpu_refiner_validate_19x22x36_4cards.txt, gpu_refiner_row_scales_accuracy.txt, gpu_refiner_bench_1080p_{first,balanced,rowscales,rowscales_weights}.txt, gpu_refine_i2v_barista_1080p_first.txt, server_test_refine.txt, thermal_refine_server_job.txt.

## What the refiner is (read from the code and the checkpoint, not assumed)
- Checkpoint appmana/MAGI-2-preview-int8 diffusion_models/magi2_refiner_int8_convrot.safetensors: 625 tensors, 6.80 GB, 30 layers, width 4096. INT8 ConvRot linears with per-output-row fp32 scales: QKV 4096->6144, output projection 4096->4096 and up/gate 4096->21840 rotate their input in groups of 256; down 10920->4096 rotates in groups of 4 (10920 is not a multiple of 256). Gates (32 per token) are bf16, norms and adapters fp32. Layers 0, 1, 28, 29 carry three copies of every weight (video, audio, text); the audio copy is never used.
- Model (fork refiner.py @ b7e50fb, SandAI refiner_data_proxy.py): plain residual stream, no hyper-connections, experts, sinks or timestep input. 32 query heads over 8 key/value heads (query head h reads key/value head h / 4), per-head RMSNorm of q and k, split-half RoPE on 96 of 128 dims, sigmoid gate per (token, head). Window: the video grid is cut into blocks of 8x4x4 latent positions; a video query attends to the blocks within 2 on every axis (at most 125 blocks = 16,000 keys) and to every text key; a text query attends to everything.
- Stage (SandAI evaluate_magi2_refiner_with_latent, fork Magi2RefinerLatent + Magi2RefinerModelSampling): trilinear upsampling (aligned corners) of the normalised preview latent [48][T][H][W] to [48][2T-1][H2][W2]; re-noise x = s * latent + sqrt(1 - s^2) * noise with s = 0.8389104 (sqrt(alpha_bar) of the zero-terminal-SNR DDPM schedule at step 220); flow-UniPC, 5 steps, shift 5; plain guidance 2.0 on the velocity. Text features are the preview's. No audio tokens (magi2_refiner_audio_noise_scale = -1): the clip's audio is the preview's. Reference images play no part. use_cfg_trick is false in the shipped configuration.
- 1080p for 10 s: latent 63 x 68 x 120 = 514,080 video tokens (9x the preview's 57,344), block grid 8 x 17 x 30 = 4,080 blocks.

## CPU reference
- The fork's Magi2RefinerModel on CPU computes in fp32 (model dtype fp32). Small input (latent 10x6x26 = 1,560 tokens + 20 text tokens; partial blocks on every axis, 7 block columns so windows leave blocks out): 203 s.
- mref/refiner.hpp on the same input: pre-adapter 1.8e-7, every layer's attention branch and residual within 1.5e-5, output 8.8e-7 relative (cosine 1.000000000): float rounding only. 24 s for the forward (linears 20 s, attention 2 s), the INT8 weights used straight from the mapped file.

## GPU engine
- Split by position. Blocks are ordered by their column along the longer spatial axis; the order is cut into four parts of equal estimated cost; a card owns one, two or four consecutive parts with all their rows. Everything except attention is row-wise. Per layer a card receives the quantised keys and values of the neighbours' blocks within two columns of its border (about 36-53 MB each way at 1080p). All weights are resident on every card (6.13 GB; the unused audio copies are not loaded).
- A row tile of 128 slots is one attention block (valid positions first, phantom slots after), so a GEMM row tile, a query block and a key tile coincide. The attention kernel is the preview's INT8 kernel (v7 arithmetic) walking a list of key tiles per query block.
- Text rows live on every card. A text query's sum over all keys is computed in the four parts and merged on the host in a fixed order; V is quantised against per-channel maxima reduced across cards. Because the parts do not depend on the number of cards, 1, 2 and 4 cards are bit-identical.
- Residual state fp32 (as the reference), branch outputs bf16, added inside the next sweep: the state is read and written once per branch.

## Checks
| check | result |
|---|---|
| 1 card against the fork's dump (1,580 tokens) | output 0.82 % relative, cosine 0.999967; pre-adapter exact; layer 0 state 0.43 % |
| 4 cards against the CPU reference (latent 19x22x36 + 37 text = 15,085 tokens) | output 0.85 %, cosine 0.999964; state error peaks at 4.2 % (video) around layer 19 and falls again |
| 1 card == 2 cards (small shape), 1 card == 4 cards (15,085 tokens): every layer state and the output | 0 differing values |
The state error grows mid-network and shrinks towards the end in the fp32 comparison too (1.5e-5 at layer 21 against 8.8e-7 at the output): the network itself amplifies and then cancels perturbations there.

## One activation scale per row is enough for QKV and up/gate (latent 19x22x36, 4 cards, output error against fp32)
| QKV input | up/gate input | output error |
|---|---|---|
| per (row, 256-group) | per (row, 256-group) | 0.80 % |
| per row | per (row, 256-group) | 0.86 % |
| per (row, 256-group) | per row | 0.77 % |
| per row | per row | 0.85 % |
Differences are within the run-to-run spread of such comparisons, and both inputs come straight from an RMSNorm. One scale per row lets these two products use the 4x4 wave tile (C050): on the cards that are not throttling, MLP 6.82 -> 5.87 s and QKV 1.16 -> 0.97 s per forward. Default: per row for QKV and up/gate; per (row, 256 columns) for the output projection (gated heads differ in size, C059) and for down (SwiGLU output rotated only in groups of 4).

## Timing at 1080p (514,080 + 69 tokens, 4 cards, ms per forward on the busiest card unless noted)
| stage | first version | final defaults |
|---|---|---|
| MLP (up/gate + SwiGLU + down) | 7,432 | 5,870-6,940 |
| attention, video queries | 5,114 | 4,810-5,400 |
| gates + QKV | 1,272 | 970-1,110 |
| gate + output projection | 967 | 900-1,020 |
| state sweeps + quantise | 865 | 750-770 |
| q/k/v prep | 392 | 360-400 |
| border keys/values exchange | 372-464 | 400-490 |
| text queries + merge, V maxima, adapters | ~200 | ~200 |
| wall per forward | 16.8 s | 15.8-16.4 s |
- Memory: 15.1-15.9 GB per card standalone; 24.3-25.7 GB in the server next to the preview engine's residents.
- Refining a clip (10 forwards): 178.9 s with the first version (command line); 172.1 s as a server job, including 8 s to load the refiner's weights, which are on the cards only during that stage.
- C042 had modelled about 150 s (85 s linears + 65 s attention): measured about 95 s + 52 s, plus sweeps and exchanges.

## Against the fork's own implementation (the project's rule: every library path is measured against ours)
One R9700, latent 63x34x60 = 128,520 video tokens + 69 text tokens (960x544 for 10 s; the largest clip one card holds either way), one forward (oracle/oracle_refiner_gpu_time.py, results/gpu_refiner_fork_vs_ours_960x544.txt):
| | time per forward | peak device memory |
|---|---|---|
| fork (PyTorch 2.9.1+rocm7.2.4, bf16 compute on the INT8 weights) | 275-278 s | 15.6 GB |
| ours (one card) | 14.1 s | 15.9 GB |
19.6x on the same card. At 1080p the fork would need its host-residual path on one card (not timed); ours uses the four cards.

## What limits it now
- Equal-cost parts did not shorten the forward: with equal work, card 0 (PCI 43:00.0) needs 15.8 s of kernel time where the others need 13.9-14.3 s; under this load it sits at 105-110 C with its clock at 2.0-2.2 GHz. Giving it 11 % less work (RF_WEIGHTS=0.89,0.975,0.975,1.0) brought 16.2 -> 15.8 s, and the other cards then slowed down themselves. All four cards run at 2.2-2.6 GHz during the refiner and at 3.0-3.4 GHz when lightly loaded: cooling is worth more than any further rebalancing. The weights stay as a switch (Refiner::weights), default equal.
- Not done: overlapping the border exchange with attention on interior blocks (about 3 % of a forward).

## Through the server
- Jobs take "refine": true (plus refine_width / refine_height / refine_steps / refine_cfg); POST /api/v1/jobs/<id>/refine refines a finished job from its saved 540p latents. scripts/server/test_refine.py: validation, one job that samples and refines, refinement from latents, cancel during the refiner, memory back to idle afterwards: all pass.
- Full size, refinement of the 540p news clip from its latents: text 2.8 s, refiner 172.1 s, decode + mux 176.3 s, 351 s in total. The decode is now the longest stage: see C068.
- Looked at: i2v barista and news clips, same frames side by side with the 540p clips (runs/*_1080p_refined*_cmp.png): same content and timing, visibly finer detail (hair, skin, fabric, edges).
