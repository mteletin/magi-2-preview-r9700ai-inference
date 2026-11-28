---
id: C063
title: Speed work on the 4-GPU engine: the two guidance forwards interleaved cut a sampler step from 11.0 s to 9.0 s; attention v7 gives 3-6% on real data (12.6% on the dense benchmark); skipping "unimportant" keys does not pay because real attention is dense; one card throttles at 113 C
kind: conclusion
basis: experiment (4 GPUs at 540p; attention kernels on random data and on real dumps; sysfs sensors under load)
status: settled for the measurements; the full-clip time and the temperature log are in the addendum
date: 2026-11-28
depends_on: C062 C046
---

Raw: results/gpu_tp4_bench_896x512.txt, results/gpu_tp4_validate_256x144.txt, results/gpu_attn_v6_first.txt, results/gpu_attn_replay_v7.txt, results/gpu_forward_validate_256x144_step5_attn_v7.txt, results/gpu_gather_test.txt.

1. Interleaved guidance pair (engine4.hpp, forward_pair). Each card holds one resident engine and one context per sequence; the eight host threads (4 ranks x 2 sequences) launch kernels on the card's default stream and copy on a private non-blocking stream after an event marks their own kernels done. While one sequence exchanges data over PCIe, the other sequence's kernels keep the card busy.
   540p: cond alone 5.42 s, uncond alone 5.54 s (10.96 s back to back) -> 9.00-9.04 s for the pair, i.e. per sampler step. 14.8 GB of device memory per card. Outputs of both sequences stay bit-identical to the single-GPU engine (tp4_test validate, three interleaved passes, 0 differing values).
   The expert loader is shared by the two sequences on a card (acquire / release of the two rotating slots under a mutex).
   What cannot be improved in the transport itself (rt/gather_test.hip): 12.3-13.0 GB/s into each rank with pageable or page-locked host memory, with the three uploads in sequence or on three parallel streams; cross-card copies 5 GB/s.

2. Attention kernel.
   - Skipping does not pay. On real attention inputs (step 5, 7 layers) only 0.1-7.6% of (wave, 64-key tile) pairs have their best score more than 16 bits below the running maximum (0.3-13% at 12 bits), and 0.1-3.5% of 16-key groups have all-zero 8-bit probabilities. Conditional value WMMAs cost 15% on their own. Real attention is dense at this granularity.
   - LDS-only barriers and a tiled V layout change nothing measurable here (68.4-68.5 ms against 69.2 ms).
   - v7 (128-key tiles so the value product folds into the output once per 128 keys; score accumulators started at the float-bias bits so scores are never converted int->float; no register prefetch of the next tile, which had pushed the kernel into spilling: 256 VGPRs + 220 B of scratch, 2x slower): 62.5 ms against 70.3 ms for 6 heads at 57,651 tokens on random data (163 vs 145 TOPS-eq), 218 VGPRs, no scratch.
   - Accuracy on real data, v7 against v5 (both with Hadamard-128): video +0.02..0.15 points (e.g. 0.92 -> 1.07 at layer 20), audio mostly +0..0.1 but +0.3..0.5 in layers 2, 37, 39 (0.88 -> 1.34 at layer 37, step 0), worst single head up to 2.9% (was 1.5%). Cause: probabilities are quantised against the best score of 128 keys instead of 64.
   - Engine default therefore: v7 for query blocks that hold only video queries, v6 (64-key reference, same arithmetic as v5) for the blocks with the audio and text queries (0.5% of queries). Whole-forward check against the CPU fp32 reference at step 5: per-layer mean 1.96 / 0.87 / 0.49 % (was 1.93 / 0.87 / 0.49), output video 4.69% (was 4.57), audio 1.32% (was 1.48); still at the bf16 reference's own distance (4.45 / 1.19).
   - In the engine the attention stage drops only 3-6% (2637 / 2471 / 2446 / 2363 ms per rank, was 2702 / 2595 / 2551 / 2505): the dense benchmark overstates the gain on real data.
   - Fixed on the way: a 16-key group made only of padding has a ~0 scale, so its masked scores came out as 0 instead of -inf and entered the row sum as weight-1 keys with zero value. Affected sequences with 16+ padding keys (the uncond prompt at both sizes); the effect was below what the validation could see.

3. Thermal limit. Under sustained 4-GPU load (sysfs, sampled every 3 s): card 0000:43:00.0 (rank 0) junction 104-113 C against a 110 C critical limit, core clock down to 2.13-2.2 GHz; 46:00.0 105-110 C; 03:00.0 100-109 C; 06:00.0 81-94 C with clocks up to 3.2-3.3 GHz. Fans were at 3,800-4,900 rpm (PWM 183-211 of 255), not at their maximum. Rank 0's attention is ~10% slower than rank 3's, and because the ranks work in step every forward waits for the hottest card.

Addendum (full clip with everything above): 896x512, 10 s, 100 steps, seed 42, barista prompt, 4 GPUs interleaved: sampling 922.5 s = 15.4 min (9.22 s per step, 9.09 without the first), 15.7 min including start-up (results/gpu_sample_896x512_100steps_barista_tp4i.txt). The 2-GPU run of the same clip took 38.4 min, the first 4-GPU run 19.4 min.
- Because the attention kernel changed, the latents are not those of the earlier clip (video cosine 0.89, audio 0.98: the usual trajectory divergence). Decoded and inspected: same scene, same composition and sharpness (runs/barista_896x512_100steps_tp4i.mp4, contact sheet _sheet.png); audio level and spectral balance match the first clip (rms 0.0341 vs 0.0355, long-term log-spectrum correlation 0.998, octave bands within 0.5 dB on average).
- Temperature over the whole clip (results/thermal_tp4_clip.txt, every 10 s): cards 0000:43:00.0 and 0000:03:00.0 at 110 C junction for 96% of the samples with their fans at the maximum (5,050-5,100 rpm, fan_max 5,100), core clock median 2.21 and 2.44 GHz; 0000:46:00.0 median 107 C (fan 5,900 of 8,000 rpm); 0000:06:00.0 median 97 C (fan 5,160 of 8,000 rpm), clock median 2.57 GHz.
  Correction to section 3: in short runs the fans were still ramping (75% PWM); over a full clip the two hottest cards do reach their fan maximum and still sit at the 110 C throttle point. Forcing the fans would not help those two; the limit is airflow or ambient temperature.
