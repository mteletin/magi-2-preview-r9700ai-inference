---
id: C024
title: Quantisation residuals are spectrally white: weight-space SVD correction is useless
kind: conclusion
basis: experiment (CPU, numpy SVD)
status: settled for weight-space low-rank; activation-aware variant untested
date: 2026-11-28
depends_on: C022
---

results/residual_spectrum_cpu.txt. Energy in top-16 singular directions of (W_int8 - W_low): dense qkv 4.0% (white-noise reference 3.7%), expert gate 15.2% (ref 11.9%), expert down 11.9% (ref 11.9%); same for 4- and 6-bit. A rank-r correction from plain SVD removes ~r/min(N,K) of the error, i.e. almost nothing per parameter spent.
Matches EoRA's argument that naive SVD of the error underuses rank; only an activation-weighted correction (error projected onto the input-activation eigenspace) can help, and only if real activations are anisotropic (needs capture, A007).
