---
id: C061
title: On a mid-trajectory step the 8-bit GPU engine deviates from the fp32 reference as much as the model's own bf16 numerics do (video 4.6% vs 4.4%, audio 1.5% vs 1.2%); first clips sampled and decoded entirely on the GPUs
kind: conclusion
basis: experiment (CPU reference forwards in three numeric modes vs the GPU engine, same input; GPU sampling runs; one prompt for the numeric comparison)
status: settled for one prompt / two noise levels at 4,915 tokens; perceptual quality of the 540p clips still to be judged by the operator
date: 2026-11-28
depends_on: C060 C059 C032 C055
---

Raw: results/gpu_forward_validate_256x144.txt (step 0), results/gpu_forward_validate_256x144_step5.txt, results/forward_floor_256x144_step5.txt (scripts/analysis/forward_floor.py), results/gpu_sample_256x144_10steps.txt.

One forward, same input (x_t of step 5 of the 10-step CPU run, sigma 0.875, barista prompt, 4,915 tokens), deviation of the model output from the CPU fp32 forward:
| numerics | video rel err | audio rel err |
|---|---|---|
| CPU, bf16 rounding of every linear / expert input (the official numerics, C032) | 4.45% (cos 0.99901) | 1.19% (cos 0.99993) |
| CPU, W8A8 emulation with per-row scales, fp32 attention | 4.26% (cos 0.99910) | 1.92% (cos 0.99982) |
| GPU engine: W8A8 with per-group scales, INT8 attention, bf16 state | 4.57% (cos 0.99897) | 1.48% (cos 0.99989) |
At step 0 (sigma 0.99986) the GPU engine is at 1.67% / 0.83%; no floor reference was run there.
Reading: the difference between any two numerically different forwards is set by expert-routing flips (C031), so the GPU engine cannot be told apart from the bf16 reference on video, and on audio it sits between the bf16 reference and per-row W8A8 (the per-group scales of C059 are what moved it below the per-row emulation). Per-layer errors at step 5 are the same as at step 0 (mean 1.93 / 0.87 / 0.49 %, worst audio 1.8%).

Sampling on the GPU engine (engine/hip/rt/sample_gpu.hip: host UniPC + dual CFG exactly as the CPU sampler, two engine forwards per step):
- 256x144, 10 s, 10 steps, seed 42: 2 minutes (the CPU reference needed about an hour). One-GPU and two-GPU runs (cond forward on one card, uncond on the other) give bit-identical latents.
- Against the CPU fp32 sample from the same noise the trajectories separate as expected: guided audio prediction differs 5.8% at step 1, ~19% mid-way, 36% at the end (cosine 0.94); final video latent 53% (cosine 0.86). CFG multiplies a per-forward difference by roughly 6 (video) to 9 (audio), and each step feeds the next.
- Decoded side by side (runs/barista_256x144_10steps_gpu.mp4 / _fp32.mp4 and the *_sheet.png contact sheets): same scene, same composition (warm blurred cafe, a white cup entering in the last second), same (low, 10-step thumbnail) quality; audio loudness identical (rms 0.0324 both).
- Video decoding now runs on a GPU with the fork's VAE through torch-ROCm (scripts/gpu/decode_gpu.sh): 125 frames at 256x144 in 1.4 s; on the CPU this took hours beyond 64x64.

Not yet covered: other prompts, the bf16 floor at 540p, any listening test. The audio gap to the bf16 reference (1.48% vs 1.19%) is where the planned bf16 attention lane for audio queries applies.

Addendum (same day): first 540p clips. 896x512, 10 s, 100 steps, seed 42, CFG 5 / 7, base stage only (no refiner), two clips at once on the four cards (one engine per card, cond and uncond forwards side by side):
| clip | GPUs | s per step | sampling | decode on one GPU |
|---|---|---|---|---|
| sp_en_barista | 0 + 1 | 23.05 | 38.4 min | audio 2.7 s, video 15.1 s (tiled) |
| mu_piano | 2 + 3 | 22.09 | 36.8 min | audio 5.1 s, video 15.0 s (tiled) |
Raw: results/gpu_sample_896x512_100steps_barista.txt, _piano.txt. Outputs: runs/barista_896x512_100steps_gpu.{mp4,wav,safetensors}, runs/piano_896x512_100steps_gpu.{mp4,wav,safetensors}, contact sheets *_sheet.png.
What the frames show (contact sheets inspected): barista - a woman in a sunlit cafe pours milk, holds a cup with latte art, slides it across a wooden counter and smiles, i.e. the prompt beat by beat, sharp and temporally consistent; piano - close-up of hands on a Steinway in a concert hall with the camera circling. No visible quantisation artefacts at contact-sheet scale.
Audio, objective only (scripts/analysis/wav_compare.py): barista rms 0.0355, peak 0.51, energy in the 125 Hz - 4 kHz bands (consistent with speech and cafe noise); piano rms 0.0079 (-42 dBFS), peak 0.037, almost nothing above 1 kHz (-28 dB at 1-2 kHz, -50 dB above). Whether the quiet, dull piano is the model's rendering of "calm" or a defect cannot be decided without listening or a reference; there is no fp32 reference at this size.
The 540p decode needs the VAE's tiled fallback, which requires torch inference mode (fixed in oracle/oracle_decode.py).
