---
id: S013
title: Activation-aware compensation (GPTQ-style, per expert, expert-balanced calibration) cuts W4 per-layer output error well below the 7.3% RTN figure
kind: supposition
basis: reasoning + literature (GPTQ, MoEQuant, EAQuant)
status: untested; needs real activations
date: 2026-11-28
depends_on: C022 C024 A007
---

Gain depends entirely on activation anisotropy (with isotropic inputs GPTQ == RTN). MoE caveat from MoEQuant/EAQuant: rarely-routed experts get too little calibration data; balance it. Compute is cheap (K=256 Hessians for gate/up, 1280 for down; ~331k small problems); data collection is the cost.
