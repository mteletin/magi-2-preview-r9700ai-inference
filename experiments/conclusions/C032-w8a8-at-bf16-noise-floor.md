---
id: C032
title: W8A8 divergence is at the model's intrinsic BF16 noise floor (flips 14.8% vs 12.9%; video 36% vs 32%; audio 13% vs 12%)
kind: conclusion
basis: experiment (CPU, same tiny input as C031)
status: provisional (out-of-distribution input, see S016)
date: 2026-11-28
depends_on: C031
---

results/magi2_compound_tiny_2.txt. Reference = fp32 activations (oracle semantics). BF16 rounding of every linear/expert input (as SandAI's bf16 reference does): 12.9% routing changes, output video 31.9%, audio 12.4%. INT8 per-row activations (W8A8) everywhere: 14.8%, video 35.9%, audio 13.0%. W8A8 in one layer only (2 or 20): 6.9-13.4% changes, video 28-35%.
Implications:
1. Per-forward fidelity to an fp32 reference is not a meaningful target for this model: even its official bf16 numerics diverge ~30% per forward once any routing decision flips. Exact error correction of a single forward cannot beat this floor.
2. The right yardstick for any numeric format (W8A8, W6A8, W4A8, INT8 attention): EXCESS divergence over the bf16 floor on the same inputs, and above all sample quality over full trajectories.
3. Error-correction effort should target systematic (mean) error, which compounds over steps (C026, C027); flip-driven divergence is decorrelated across steps and also present in the official numerics.
4. Flip-driven decorrelation between cond and uncond passes means CFG amplification (C026-2) applies to it; again equally for bf16.
