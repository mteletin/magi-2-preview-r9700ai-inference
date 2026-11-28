---
id: C042
title: The refiner upgrades video only: audio is final after the 540p base stage; refiner input = preview video latent upsampled to 1088x1920 and 2T-1 = 63 latent frames (~514k video tokens)
kind: conclusion
basis: established-fact (fork nodes_magi2.py Magi2RefinerLatent; official workflow tests/inference/workflows/magi2-i2va-refiner-0.json)
status: settled
date: 2026-11-28
depends_on: C040
---

Workflow: VAEDecodeAudio takes the PREVIEW sampler output (node 15); VAEDecode takes the refiner output (node 45); CreateVideo at 25 fps. Refiner: CFGGuider cfg 2.0, flow_unipc 5 steps.
Magi2RefinerLatent: trilinear upsampling of the preview video latent to (2T-1, 1088/16, 1920/16) = (63, 68, 120) -> 514,080 video tokens; no audio stream.
Consequences: (1) audio quality is decided entirely in the base stage, so all audio-first numerics work targets the base model; (2) the operator can listen after the base stage and refine only good takes; (3) refiner estimate revised from ~1.3 min (C041 assumed 32 frames) to ~2.5 min (modelled: linear ~85 s + windowed attention ~65 s on 4 GPUs at measured kernel rates).
