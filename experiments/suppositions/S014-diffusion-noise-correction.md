---
id: S014
title: PTQD-style correction (correlated-part rescale, channel bias correction, variance-schedule calibration) reduces error compounding across denoising steps
kind: supposition
basis: literature (PTQD NeurIPS'23, QNCD)
status: untested
date: 2026-11-28
depends_on: -
---

Diffusion-specific: models the quantised model's output error as k*true_output + bias + Gaussian noise; corrects k and the bias, and absorbs the residual variance into the sampler's noise. Near-zero runtime cost. Applies to W8A8 too, not only low-bit. Needs teacher (INT8) vs student outputs on calibration inputs at several timesteps. Caveat: PTQD was shown on stochastic samplers (DDIM/DDPM-style variance); MAGI-2 uses FlowUniPC (deterministic ODE), so the variance-absorption part may not transfer; bias/correlation correction should.
