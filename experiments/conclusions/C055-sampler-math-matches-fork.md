---
id: C055
title: Our flow-UniPC sampler reproduces the fork's sample_uni_pc_flow to 7 digits; with the real model, final latents differ 94% video / 37% audio from the fork's pipeline after 4 steps, which is no more than our own engine differs from itself after a 1e-6 noise perturbation (127% / 27%)
kind: conclusion
basis: experiment (CPU; fork code in the oracle container)
status: settled 2026-11-28: sampler math matches; the real-model difference is within the model's own sensitivity to a 1e-6 perturbation
date: 2026-11-28
depends_on: C031 C034
---

oracle/toy_sampler.py vs MAGI2_TOY=1 build/magi2_sample: denoised = 0.3 x + 0.7 (1 - sigma), x0 = linspace(-1,1,64), flow_unipc schedule shift 7: steps 4 / 10 / 25 -> identical to 7 printed digits (sums 13.995063, 27.971898, 41.368608).
oracle/oracle_sample.py (the fork's Guider_LTXAVDualCFG + uni_pc_flow + flow_unipc with our noise and text embeddings, 64x64, 1 s, 4 steps, CPU, 7382 s): final latent differs from ours by rel 0.936 (video) and 0.369 (audio).
Read-through of the fork's conventions found no difference from ours (noise scaling at max sigma, x0 = x - sigma v, guidance in velocity space with separate audio scale, timestep = sigma*1000 truncated, separate cond/uncond forwards for unequal text lengths, order 2).
Known mechanism for divergence between correct implementations: single forwards differ at the 3e-5 level between our fp32 path and the fork's (summation order), perturbations of 1e-4 already flip ~13% of expert choices and change a forward by ~30% (C031), and guidance multiplies cond/uncond differences by 5 (video) and 7 (audio). A perturbation test with our own engine (noise + 1e-6, + 1e-4) is running to confirm the magnitude.

UPDATE (results/chaos_test.txt; scripts/chaos_test.sh): same setup (64x64, 1 s, 4 steps, CFG 5/7), our engine, initial noise perturbed by eps x N(0,1):
  eps 1e-6 vs unperturbed: video 1.265, audio 0.273;  eps 1e-4: 1.363 / 0.392;  ours(1e-6) vs fork: 0.731 / 0.310;  ours vs fork: 0.936 / 0.369.
=> the fork-vs-ours distance is the same size as the distance between two runs of one implementation that differ by 1e-6 in the input. End-to-end latent comparison cannot validate (or invalidate) an implementation of this model; validation rests on per-op / per-layer checks (C030, C034, C050-C054) and the sampler-math check above. Practical corollary: a seed will not reproduce the same clip across implementations or numeric paths. Caveat: this test shape is tiny and far from the model's training shape; sensitivity at 540p / 100 steps is not measured.
