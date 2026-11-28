---
id: C065
title: Reference images (image-to-video) work on the 4-GPU engine exactly as in SandAI's pipeline: CPU reference matches the fork with two references (8e-6 / 5e-5), the 4-GPU split stays bit-identical; found and fixed a cross-card deadlock in the shared expert slots
kind: conclusion
basis: experiment (fork oracle on CPU, CPU reference, GPUs 0-3) + established-fact (SandAI and fork source, cached in docs-cache/sandai-src)
status: settled for one and two references at 256x144 and one reference at 896x512; more than two references and non-16:9 references run through the same code but were not sampled
date: 2026-11-28
depends_on: C062 C063 C064
---

Raw: results/ref_validate_tiny_refs.txt, results/gpu_tp4_validate_refs_256x144.txt, results/gpu_forward_validate_refs_256x144.txt, results/gpu_sample_i2v_barista_896x512.txt, runs/i2v_barista_*.
Code: mref/magi2.hpp (Layout.refs, Refs, load_refs, make_rope, pre/post adapters), mref/magi2_fast.hpp, hip/rt/engine1.hpp + engine4.hpp (NC/Nc, set_refs, slot rule), hip/rt/sample_gpu.hip ([refs.st]), ref/tools/te_encode.cpp ([figures] [hint]), oracle/oracle_ref_encode.py + scripts/gpu/ref_encode.sh, scripts/generate.sh.

## How MAGI-2 uses reference images (established fact: SandAI inference_engine.py / preview_data_proxy.py, fork model.py / nodes_magi2.py)
- Each image: letterboxed on white with its long edge at the clip's long edge, floored to multiples of 32 (Lanczos), encoded with the fp32 Wan 2.2 encoder (mean, one latent frame), normalised like the clip latents -> h x w rows of 48 channels in the video modality (896x512 -> 32x56 = 1,792 rows).
- Each image also contributes one text-modality row: the prompt's text features averaged over the tokens of "<Figure k>" (zero vector if the prompt never mentions it), stored in bf16.
- Positions: image k sits at time T + 2 + k (T = clip latent frames) on its own 1 x h x w grid; its special token sits at (T + 2 + k, -1, -1) with the image's grid sizes. Timestep: 0 for reference rows and special tokens (clean conditioning); they are never denoised and produce no output.
- Both guidance forwards (conditional and negative) carry the same references and special tokens.
- Prompt: whenever a job has references SandAI appends "The first frame refers to <Figure 1>" - as a "reference_layer" entry for a JSON-object prompt, otherwise glued to the end of the text as `reference_layer:The first frame refers to <Figure 1>` with no separator. The CLI takes one image (first frame) or a JSON map {"<Figure N>": path}; images are ordered by the sorted key strings. The docstring says the image "conditions the whole clip rather than becoming its first frame".
- Not in the model: no audio reference, no video reference, no continuation input (answers the operator's earlier question from source).

## Validation chain (experiment)
1. Fork oracle vs our CPU reference, tiny layout (2x4x4 video, 8 audio, 16 text) with two references (3x5 and 2x2): pre-adapter 6.8e-7, every layer teacher-forced <= 9.2e-7, free-running end to end 7.7e-6 (video) and 5.1e-5 (audio), cosine 1.000000. So rows, positions, timesteps and special tokens are the fork's.
2. Single-GPU engine vs CPU reference, 256x144 with two references (9x16 and 5x8; 5,101 tokens): after the pre-adapter 0.15 / 0.16 / 0.17 % (video / audio / text; bf16 storage), layers alone mean 2.0 / 0.95 / 0.49 %, free-running output 2.8 % video (cos 0.9996) and 1.1 % audio (cos 0.99994): the same level as without references (C060, C061).
3. Four GPUs vs single GPU with the same references: 0 mismatching values in the stream state after the pre-adapter and all 40 layers, for both prompt layouts, and 0 differing outputs in 12 interleaved cond+uncond passes run while the host CPU was fully loaded.
4. Real use: reference = frame 70 of our own barista clip, new prompt (hand the cup over, "Careful, it's hot!"). 256x144 / 10 steps: the clip opens on the reference composition (same person, clothes, cup, grinder, window) and continues from it. 896x512 / 100 steps: see the addendum.

## Cost
One 896x512 reference adds 1,792 video rows and 1 text row to both forwards: 9.57 s per sampler step instead of 9.13 s on the same warm cards (+5 %; results/gpu_tp4_bench_896x512_1ref.txt vs gpu_tp4_bench_896x512_slotfix2.txt), about 16.2 instead of 15.4 minutes of sampling per 100-step clip. Preparing a job: text encoder 2-5 s on CPU, image encoder 4.5 s on CPU (fork's PyTorch VAE in the oracle image).

## Deadlock in the shared expert slots (found by the stress of a loaded host; not specific to references)
Each card keeps two rotating slots for routed-expert weights; the two guidance sequences of a step share them. The old rule let a sequence reload a slot as soon as nobody was using it. If one sequence ran ahead it could replace layer L by L+2 on a card before the other sequence had used L there; the late one then waited for that slot while holding L on another card, where the early one was waiting for it: all eight threads asleep (stack traces: 4 in Engine::acquire, 4 in Barrier::wait). It had not shown in earlier runs because the two sequences happened to stay in step; it appeared when a CPU job delayed some host threads. A 15-minute clip could have hung the same way.
Fix (engine1.hpp, begin_round / can_evict / claim): a layer loaded in the current forward leaves its slot only after every sequence of that forward has released it on that card. The sequence that is behind then always finds its layer, so it always advances; the one ahead waits at most two MoE layers in front. The last release also starts the background load of the slot's next layer, and finished loads are collected without blocking.
Evidence: 12 interleaved passes under full CPU load, bit-identical, no hang (before: hung in the first pass under the same load).

Speed after the fix: a first version of the fix also started the next layer's upload at release time; that put the upload on top of the host-staged exchanges (same PCIe link) and cost 0.5 s per step (9.55 s, results/gpu_tp4_bench_896x512_slotfix.txt). Loads now start where they did before, at the start of the layer while attention runs: 9.10-9.16 s per step on warm cards against 9.00-9.04 s in the earlier (cooler) benchmark, single forwards 5.44 / 5.59 s against 5.42 / 5.54 s.

## Addendum: first full image-to-video clip
runs/i2v_barista_896x512_100steps.mp4 (reference runs/ref_barista_frame70.png, prompt in the metadata of runs/i2v_barista_cond.safetensors, seed 42, 100 steps, 4 GPUs): the clip opens on the reference frame and keeps the person, clothes, cup, counter and light for the whole 10 s while the new action plays (contact sheet runs/i2v_barista_896x512_100steps_sheet.png). Audio rms 0.040, peak 0.62; not listened to by a person yet.
It was sampled with the intermediate (slower) slot code: 1,027.6 s = 10.28 s per step, 17.5 min including engine start and decoding. With the final code the same job is expected at ~9.6 s per step (measured in the benchmark, not re-run as a clip).
