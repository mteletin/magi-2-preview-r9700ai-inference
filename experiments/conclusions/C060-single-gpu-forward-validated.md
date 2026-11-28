---
id: C060
title: A full MAGI-2 forward runs on one R9700 (engine/hip/rt/engine1.hpp) and matches the CPU reference layer by layer; at 540p it takes 22 s per forward (18.4 s of kernels), attention being 62% of the kernel time
kind: conclusion
basis: experiment (one GPU; real weights; CPU reference states of one real forward at 4,915 tokens, first step; 540p timing with random latents)
status: settled for step 0 at the test size; mid-trajectory validation, sampler and multi-GPU not done
date: 2026-11-28
depends_on: C057 C058 C059 C056
---

Raw: results/gpu_forward_validate_256x144.txt, results/gpu_forward_bench_896x512.txt, results/gpu_layer_test_L05.txt, results/gpu_layer_test_L08.txt. Reference dump: runs/fwd_dump (states file 9.9 GB, can be deleted after use).

Weight handling (disk has no room for a converted 115 GB copy): dense linears and all small tensors are resident on the device in kernel layout (6.92 GB, built in 5-9 s at start); the three expert banks of each MoE layer (3.02 GB) are uploaded raw from the mmapped checkpoint (26-28 GB/s even from pageable memory) and rearranged on the device (gemm/repack_k.hpp, 10 ms per layer, 0 mismatches against the host conversion on 5.9 M bytes).

Validation at 4,915 tokens (256x144, 10 s, barista prompt, sigma 0.99986):
- Each of the 40 layers alone on the CPU's input state, error of the state after the layer (video / audio / text %): mean 1.93 / 0.95 / 0.50, worst 4.16 / 4.07 / 0.75. Dense layers 0.4-0.7.
- The audio outliers (layer 5: 4.07, layer 8: 2.1) were traced stage by stage: every kernel is normal on those layers (linears 0.3-0.8, experts sum 0.8), the error is in the MLP branch after routing flips (95.8% of audio expert sets identical) - not a kernel defect. The largest single-kernel audio error is INT8 attention on layer 5 (1.93%), which the planned bf16 lane for audio queries removes.
- Free-running GPU forward from the same latents: hidden state drifts from the CPU's (video up to 51% mid-stack, audio up to 7.5%), yet the model output is close: video velocity rel err 1.67% (cosine 0.99986), audio 0.83% (cosine 0.99997). Caveat: at the first step the velocity is dominated by the input noise, so this is the easiest step; mid-trajectory steps still have to be checked.

Timing at 540p (57,651 tokens, one sequence, one GPU, all 24 attention heads and 12 MoE heads):
| stage | ms per forward | share of kernels |
|---|---|---|
| attention (q/k/v prep + INT8 core) | 11464 | 62% |
| routing + experts | 3184 | 17% |
| merge + shared + modality experts | 920 | 5% |
| gates + QKV | 804 | 4% |
| mHC step | 611 | 3% |
| expert repack | 372 | 2% |
| output projection / branch input / split / dense MLP / adapters | 329 / 247 / 209 / 214 / 31 | 6% |
| kernels total | ~18400 | |
| expert upload if done blocking | 4195 | (hidden when asynchronous) |
Wall per forward: 25.0 s with blocking uploads, 22.0 s with the next layer's experts loading on a second stream from a helper thread (1.9 s still spent waiting). Device memory 23.7 GB of 34.2 GB.

Consequences for the clip estimate (modelled from these measurements): a 100-step 540p base clip is 200 forwards = ~61-73 min on one GPU, ~31-37 min on two GPUs running the cond and uncond forwards side by side (needs no cross-GPU traffic), and (2 x 18.4 s) / 4 = 9.2 s per step = ~15 min with ideal 4-GPU tensor parallelism before collectives. The earlier 12-13 min figure (C056) left out part of the linears and the glue. Attention is now the lever: it is 62% of the time.
