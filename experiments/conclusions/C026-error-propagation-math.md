---
id: C026
title: Error math: systematic error compounds 6x more than random over 100 steps; CFG amplifies decorrelated error 1-9x; late steps carry most weight
kind: conclusion
basis: reasoning (math on the real schedule and guidance, scripts/error_math.py)
status: provisional (first-order Euler view, ignores flow Jacobian)
date: 2026-11-28
depends_on: C025
---

results/error_math.txt.
(1) Over the 100-step schedule, a velocity error that is the same every step (systematic, e.g. bias from weight error times mean activation) reaches the output at full size (sum dsigma = 1); an error that is independent across steps shrinks by 6.1x (sqrt(sum dsigma^2) = 0.165). With 25 steps only 3.1x. => correction effort should target systematic error first.
(2) Guidance e_g = e_u + s(e_c - e_u). Amplification of rms per-forward error vs cond/uncond error correlation rho: s=5: rho 0.9 -> 2.2x, rho 0.99 -> 1.2x, rho 0 -> 6.4x; s=7 (audio): 3.1x / 1.4x / 9.2x. Cond and uncond share weights and latent, differing only in text, so rho is expected high but unmeasured. Audio is the more exposed modality.
(3) Shift 7 puts the big steps at the end: the last 10 steps carry ~44% of sum dsigma (sigma 0.44 -> 0), the last 20 ~64%, the first 50 only ~12%. Errors in late steps map most directly into the output (fine detail); early-step errors mostly change which sample is drawn (composition) rather than degrade it.
(4) Measurement design follows: decompose per-forward error into mean (systematic) and residual; measure rho between cond and uncond errors; weight evaluation by step. Comparing quantised vs teacher clips pixel-wise over-penalises early-step divergence: use per-step velocity error plus a final-quality check, not only end-to-end fidelity.
