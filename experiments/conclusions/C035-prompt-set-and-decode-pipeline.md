---
id: C035
title: English audio-diverse prompt set encoded with the fork's Qwen3.5-27B on CPU; audio/video decoding via the fork's VAEs works
kind: conclusion
basis: experiment (CPU)
status: settled
date: 2026-11-28
depends_on: C028
---

calib/prompts.json (24 English prompts: 7 speech, 4 music, 3 ambience, 3 urban, 2 animals, 2 foley, 2 quiet, 1 crowd) + workflow negative prompt + empty prompt -> calib/text/*.safetensors (cond [1, L, 5120], L 36-69 for prompts). Encoding ~2-3 min per prompt on CPU. Real embeddings have rms ~4.5 (the random test inputs used 0.5).
Decode: oracle/oracle_decode.py -> WAV (Stable Audio Open VAE, 44.1 kHz stereo, ~10 s on CPU) and MP4 (MAGI-2 turbo VAE; slow on CPU: 464 s even at 64x64, so video decoding only for selected runs).
