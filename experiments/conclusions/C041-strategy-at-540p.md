---
id: C041
title: At 540p, INT8 attention + W8A8 + expert streaming gives ~13.5 min per 10 s clip (100 steps) at ~7 GB/GPU; ~10.4 min with a 250 TOPS attention kernel; refiner adds ~1.3 min
kind: conclusion
basis: reasoning (scripts/plan_model_gpu.py on measured kernel/link rates C036-C039)
status: provisional until the engine runs
date: 2026-11-28
depends_on: C036 C037 C038 C039 C040
---

results/plan_model_gpu.txt. TP4 by heads + sequence-parallel residual streams + batched CFG; comm = 2 all-gathers (INT8, since activations are quantised for W8A8 anyway) + 2 reduce-scatters (bf16) per layer.
540p per step: attention 5.0 s (INT8) / 17.1 s (bf16 SDPA) / 3.3 s (250 TOPS target); linears 2.4 s INT8 (3.5 s bf16); comm 2.7 s (must overlap); full expert streaming 1.8 s/step (hidden behind compute).
Memory: INT8 weights resident = 32.7 GB/GPU at 540p (does not leave room for runtime, refiner, text encoder, VAE). Streaming experts layer by layer (double buffer) = ~6.8 GB/GPU at 540p, ~9.8 GB at 720p. => streaming is required at 540p for INT8 experts and is nearly free there; sub-8-bit experts are not needed for capacity.
720p (off-distribution): 33-45 min per clip; 272p: ~2-3 min. Refiner 1080p: ~1.3 min (assumes 32 latent frames; unverified).
