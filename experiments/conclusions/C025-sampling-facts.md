---
id: C025
title: Preview sampling: 100 flow-UniPC steps, shift 7, two forwards per step (dual CFG: video 5, audio 7); 32 latent frames x W/16 x H/16 + 250 audio tokens
kind: conclusion
basis: established-fact (fork source b7e50fb)
status: settled
date: 2026-11-28
depends_on: -
---

nodes_magi2.py header: LTXV Dual CFG Guider (video 5, audio 7), uni_pc_flow sampler, flow_unipc scheduler 100 steps; refiner CFGGuider 2.0, 5 steps.
nodes_lt.py Guider_LTXAVDualCFG: out = u + (c - u) * s, audio slice uses s_audio; uncond pass always runs.
samplers.py:651 flow_unipc_scheduler: sigma = shift*s/(1+(shift-1)*s), s = linspace(0.999, 0, steps+1); supported_models Magi2 shift 7.0.
Latent: video [48, (round(seconds*25)-1)//8+1, H/16, W/16] -> 32 latent frames for 10 s; audio [64, 25*seconds]. Video at 12.5 fps preview.
Consequence: A001 token geometry confirmed (448x256 -> 14336 video tokens); A002 refuted.
