# MAGI-2 on 4x R9700 - plan (draft 2026-11-28)

Goal: locally generate audiovisual clips with MAGI-2 on the 4 GPUs, using native INT8/INT4 matrix math where it measurably helps, and 4-bit expert weights to free memory. Strata/DeepSeek has to be stopped for any GPU phase; each such phase starts only on explicit confirmation.

## What we believe (see SOURCES.md for evidence levels)
- 95% of the weights are routed experts (110 GB INT8); everything else ~5.5 GB.
- The fork + comfy-kitchen HIP backend already has INT8 WMMA GEMMs for gfx1201, plus W4A8 (INT4 weights, INT8 math) and W4A4 kernels and formats. Not yet executed by us.
- Mixed 4/8-bit is therefore a quantisation + conversion task, not a kernel-writing task (if the MoE path can use the grouped W4A8 kernels - UNREAD).

## Phase 0 - finish the read (CPU, no risk) [now]
0.1 Read fork comfy/ldm/magi2/model.py: expert dispatch (loop vs grouped), shared experts, modality-specific layers, where int8/w4a8 kernels get called.
0.2 Read fork ops.py quantised forward (L2328-2400, L2487 grouped path) and comfy-kitchen int8.py / w4a8_int8.py / convrot_w4a4.py: are activations quantised on the fly, per-token or per-tensor, how Hadamard is applied.
0.3 Read scripts/convert_magi2.py, comfy/ldm/magi2/convert.py, w4a8_codec.h: exact 4-bit/6-bit codebook and packing, so we can write our own converter.
0.4 Read tests/test_hip_wmma.py + test_hip_convrot_perf.py + open issues/PRs for gfx1201 problems.
0.5 Literature: ConvRot, SVDQuant, W4A8 for DiT quality; MAGI-2 official repo details (steps, resolution, fps); license of every component.
Exit: decision memo "which formats can actually run MoE experts in the fork".

## Phase 0 result (2026-11-28)
Expert path = Triton weight-only int8 + bf16 dots with hi/lo activation split (BF16 compute, 2x work). Dense path = int8_linear (likely W8A8) via comfy-kitchen HIP. So "native INT8/INT4 math" exists for dense layers only; for experts it needs a new grouped kernel. See RESEARCH.md update 2.
New Phase 0 tasks: 0.6 compute FLOPs split experts vs dense/attention/shared from config (decides how much a new expert kernel can matter); 0.7 resolve which dense path runs; 0.8 read sampling/refiner/pipeline-parallel code (model.py L1877 forward_pipeline_stage, comfy/tensor_parallel) for how 4 GPUs get used; 0.9 check how H3 / Mobvision workers' cost compares (same fork team tuned INT8 for H3).

### Phase 0 addendum (after FLOP model)
0.10 Read sampler/guidance code: forwards per step (CFG?), steps, how latent token count follows resolution (confirm /16 and patch size), refiner cost.
0.11 Read ComfyAttention / optimized_attention path on ROCm: which backend runs (SDPA, aotriton, comfy-kitchen sage-int8), do sinks work with int8 attention, mask/windowing.
0.12 Read comfy/tensor_parallel + PP code: communication volume per layer; can CFG branches or heads go to separate GPUs.
0.13 Host topology (read-only): lspci -vv link widths/speeds, NUMA, measured later in GPU window.

## Phase 1 - quantisation analysis (CPU, uses the 251 GB RAM)
1.1 Tooling: stream tensors from the safetensors shards (no full load), dequantise INT8->float, undo/keep Hadamard as the fork does.
1.2 Level-1 weight error per expert bank and per layer for W4 (group 32/64/128, symmetric vs asymmetric, 4- and 6-bit) vs INT8 baseline; outlier statistics.
1.3 Level-2 output error with real activations: capture hidden states from the first layers on CPU (slow but bounded), router statistics (which experts are used), compare W4A8 vs W8A8 vs BF16 layer outputs.
1.4 Sensitivity ranking of the 36 MoE layers + shared/dense parts -> bit allocation proposal (e.g. layers X..Y and down_proj at 6/8-bit, rest 4-bit) with projected size per GPU.
Exit: a bit-allocation table and projected footprint. If error is unacceptable at 4-bit, 6-bit (w6a8) becomes the fallback.

## Phase 2 - converter (CPU)
2.1 Write our own converter INT8-ConvRot -> asym_w4a8_int8 (and w6a8) in the fork's exact on-disk format, per the bit allocation; verify with the fork's own loader code on CPU (unit tests, mini weights).
2.2 Produce a mixed checkpoint in /root/magi2/weights (single copy; HF cache stays the only download cache).
Exit: loadable checkpoint + size report.

## Phase 3 - GPU window A (needs your go; stop Strata; ~1-2 h)
Isolated venv/container, no system changes; record all versions.
E1 build comfy-kitchen HIP for gfx1201 + its own tests.
E2 GEMM microbench at MAGI-2 shapes: BF16 / INT8 / W4A8 / W4A4, M=1k..40k.
E3 numerical check vs BF16 reference on real weights.
E1b run the fork's Triton MoE kernel on gfx1201 (compile + correctness vs reference)
E4 single MoE-layer forward (3072 experts, top-6) time + peak memory.
E5 clocks/power under load.
E7 attention bench at S=15k/39k/116k, 24x128: SDPA/aotriton vs comfy-kitchen HIP sage-int8 (speed + error vs fp32 reference).
E8 PCIe: host->GPU bandwidth, GPU<->GPU all-reduce bandwidth/latency (RCCL), concurrently on 4 GPUs.
E9 expert streaming: copy one head's int8 experts (host pinned -> GPU) overlapped with the Triton MoE kernel; effective step time.
Exit: measured speed ratios and a go/no-go for native INT8/INT4. Restore Strata afterwards (`strata launch --preset vis1`), verify health.

## Phase 4 - end-to-end bring-up (needs your go)
4.0 Download remaining pieces on CPU first (text encoder int8 ~?GB, VAEs, refiner), checking disk.
4.1 Staged loading (text encoder -> unload -> transformer), parallel mode as the fork supports (pipeline PP, tensor TP; start from whichever the MoE path supports; PCIe only so prefer low-communication).
4.2 Progressive tests E0-E3 from the brief: smallest latent, 1 step; ~272p few steps; 16 steps; then 480p. Log memory/timing per the brief's CSV.
4.3 Output validation with ffprobe + eyeball/listen.

## Phase 5 - quality and speed
5.1 A/B INT8 vs mixed 4/8-bit outputs, same seed/prompt; choose allocation.
5.2 Expert placement/offload tuning, attention INT8 (sage) if it helps, batch size.
5.3 Decide about refiner / 1080p, I2V.

## Kernel work options for experts (decision after 0.6 and E2/E4)
K0 nothing: keep Triton bf16 kernel, 4-bit weights only for capacity (dequant in-kernel).
K1 patch Triton kernel to dequant packed 4-bit inside the load (small change, capacity win).
K2 new HIP grouped GEMM on iu8 WMMA built from gemm_wmma.h tiles (W8A8), then W4A8 via w4a8_codec decode. Largest speed potential, largest effort + quality validation.

## Risks / unknowns (carry forward)
- MoE dispatch may loop over experts (slow) or may not use the grouped kernels for our format.
- 4-bit activations (W4A4) quality on a 100-step loop: treat as experiment only; W4A8 first.
- GPU page fault that killed DeepSeek's engine on 2026-11-27: cause unknown; watch for repeats during GPU phases.
- ROCm/PyTorch versions for building the extension: choose from what already works here (vllm rocm image has torch+gfx1201); do not touch the host install.
- The community timing numbers (~10 min per 10 s clip at 480p, 16 steps) are on other hardware; our expectation is unknown until Phase 3/4.
- Licence: check Qwen3.5-27B, VAEs, refiner before any redistribution of derived weights.

## Decisions needed from you
1. OK to download the remaining small components (VAEs, refiner ~7 GB) and the text encoder during Phase 0/1? (text encoder size to be checked first)
2. When to schedule GPU window A (Strata down for the duration).

---
## Progress log
2026-11-28 Phase 1 started on CPU: engine/ref library (C015), W8A8 error probe (C016), RTN low-bit error across layers (C017), kurtosis (C018), capacity table (C019). Key consequence: weight statistics cannot rank layers, so per-layer bit allocation needs real activations. Next on CPU: better weight quantisers (S011), activation capture (S009), end-to-end reference layer chain.

## Error-correction track (added 2026-11-28; ordered by cost/benefit)
EC0 Measure compounding first: full-layer C++ reference (attention, MoE, hyper-connections, norms, RoPE) + calibration inputs (real latents via VAE encode, noised at sampled timesteps; text embeddings) -> teacher (INT8) vs student error after 1, 10, 40 layers and over a short denoising run. Needed by the engine anyway.
EC1 PTQD-style output correction (channel bias + correlated-part scale per timestep bucket) for W8A8 and low-bit (S014). Cheap.
EC2 Propagation-aware, expert-balanced GPTQ for low-bit experts (S013): each layer calibrated on the quantised model's own inputs, target = teacher output.
EC3 Block reconstruction / learned rounding (BRECQ/AdaRound style), GPU window.
EC4 Distillation (S015) only if 4-bit is required and EC1-EC3 fall short.
Ruled out: weight-space SVD low-rank correction (C024).

## Self-generated (data-free) calibration (decided 2026-11-28, no external clips)
Source of inputs = the INT8 model itself (as Q-Diffusion / MoEQuant EBSS do): our own prompt set (diverse: people/dialogue, music, nature, city, animals, objects, motion types, camera moves; some CJK as the tokenizer isolates CJK), text-encoded by the int8 Qwen3.5-27B, trajectories sampled by the INT8 teacher from pure noise with the real guider (2 forwards/step).
Capture per layer: input means (bias correction C027), second moments / Hessians per expert (GPTQ S013), routing counts (expert balance), cond vs uncond error correlation (C026-2), per-step error weighting (C026-3).
Affordability on CPU: reduced size (A011) 256x144x2 s ~1.35k tokens ~17 TFLOP/forward ~20-40 s per forward with native kernels -> ~25-step trajectory in ~15-30 min. Full-size statistics re-checked in a GPU window.
Prerequisite: a reference implementation that can run full forwards on CPU. Two candidates, both needed: (a) the fork's own PyTorch code on CPU as golden oracle (authors' semantics), (b) our C++ engine validated against (a).

## Status 2026-11-28 (evening)
- Golden oracle working on CPU (C028). Next: C++ full-layer reference (fp32 semantics of the fork: MultiModalityRMSNorm, modality linears, attention with sinks/gates/qk-norm/fourier RoPE, hyper-connections with sinkhorn, multi-head MoE routing incl. expert_bias_ema/route_scale, shared + modality-shared experts, swiglu7, Pre/PostAdapter), validated against oracle/out/tiny_forward.safetensors layer by layer.
- Then: toggle formats per layer in the C++ reference to measure compounding directly (EC0), text-encode our prompt set with the oracle, generate small-size self-calibration trajectories with the native engine.

## Status 2026-11-28 (night)
- C++ reference validated against the oracle (C030). EC0 started: routing flips make single forwards chaotic (C031); W8A8 sits at the bf16 noise floor (C032).
- Evaluation rule from now on: excess over the bf16 noise floor per forward, then trajectory-level sample quality. Exact per-forward error correction is capped by the floor.
- Next (CPU): (1) text-encode a prompt set with the oracle (Qwen3.5-27B int8 on CPU) for in-distribution inputs (S016); (2) rerun floor test at sigma 0.999 with real text; (3) add W6A8/W4A8 weights (lazy per-expert quantisation cache) to the same test; (4) trajectory-level comparison at small size (full 100-step sampler with dual CFG) bf16-floor vs W8A8 vs W4A8, measured on latent statistics and decoded output.

## Operator priorities (2026-11-28)
- Audio quality ranks above video quality: a decent video with good audio is acceptable, good video with wrong audio is not. Every numeric/speed decision is judged on audio first.
- Calibration and evaluation prompts: English only (calib/prompts.json, 24 prompts across speech, music, ambience, urban, animals, foley, quiet, crowd + the workflow's negative prompt).
- Consequences to evaluate: (a) an "audio precision lane": audio tokens are 250 per 10 s clip vs 14k-116k video tokens, so running them at higher precision costs <2% compute; (b) audio CFG is 7 vs video 5, so audio is the more exposed modality under guidance (C026-2); (c) audio-specific weights (modality index 1 in layers 0,1,38,39 and modality-shared experts, audio post-adapter) can stay INT8/fp32 at negligible memory cost.

## Audio-first evaluation protocol (draft 2026-11-28)
Size 256x144, 10 s (4915 tokens: training length kept, video small to keep CPU cost down; A011). Seeds fixed per prompt.
A. Per-step (teacher-forced) audio error: fp32 reference trajectory saves x_t every step; each numeric mode re-predicts guided x0 at selected steps from the SAME x_t -> audio-latent error vs fp32, excess over the bf16 floor, weighted by step size (C026-3). Cheap: ~10 forwards per mode per step set.
B. End-to-end listening set: full trajectories per mode for a few prompts (speech, music, ambience, foley), decoded to WAV; metrics: log-mel spectral distance and envelope correlation vs fp32 reference, plus the operator listening.
C. Modes: fp32 (reference), bf16 (official-like floor), w8a8, w8a8_lane_audio, w8a8_lane_audiotext; later w6a8/w4a8 weights.
Cost on CPU at the current ~100-200 s per forward: one 100-step trajectory = 200 forwards = 6-11 h; 25-step trajectory 1.5-3 h. Plan: A on ~6 prompts with 25-step references; B on 2 prompts. Larger sweeps wait for the GPU engine.

## Build order (revised 2026-11-28 for 540p/1080p targets, see DESIGN-NOTES v2)
G1 attention kernel (INT8/FP8 + sink + LSE + bf16 lane), validated vs fp32 reference and benchmarked vs ck / SDPA.
G2 HIP runtime: device memory pools, streams, one host thread per GPU, code-object loader; pinned host expert store + per-layer double-buffered H2D streaming.
G3 custom P2P collectives (INT8 all-gather, bf16 reduce-scatter) + overlap; measure H2D/P2P contention (E8e).
G4 W8A8 dense GEMM (fused rotate+quant producer) and grouped expert kernel; mHC/norm/rope/swiglu kernels.
G5 full forward TP4+SP on 4 GPUs, validated vs CPU reference (bf16-floor tolerance) -> sampler on GPU -> audio-first quality study (minutes per clip instead of hours).
G6 refiner + text encoder + VAE on GPU; end-to-end 540p -> 1080p.

## Operator decisions (2026-11-28, evening)
- DEFAULT: native shapes: base 896x512 (540p), 10 s clips (the only supported duration), 100 steps, dual CFG 5/7; refiner 1088x1920, 5 steps, CFG 2.
- OPTIONS kept open for experiments (operator, 2026-11-28): fewer base steps; 272p base (448x256, an official preset) + refiner. No 720p base.
- Two gears:
  Gear 1 "540p raw": base stage only -> 540p video + final audio; ALWAYS save the 540p latent (video+audio) next to the output.
  Gear 2 "1080p": Gear 1 + refiner as a latent-space post-process on the saved 540p latent (can run later, on chosen takes); audio from Gear 1 unchanged.
- Small CPU shapes stay for correctness tests only; quality evaluation happens at the native shape on GPU.

## 4-bit track (after the 8-bit kernels; operator request 2026-11-28)
Hardware: RDNA4 has INT4 WMMA (v_wmma_i32_16x16x32_iu4, 766 TOPS peak = 2x INT8; compiles, C013); no FP4.
A. Attention: INT4 Q*K^T only (per-thread/per-segment scales + Q smoothing, as SageAttention2, which reports no end-to-end loss on CogVideoX/HunyuanVideo/Mochi with INT4 QK + FP8 PV; per-tensor INT4 QK blurs video). P*V stays 8-bit: 4-bit P/V (SageAttention3 FP4) shows visible degradation on Wan 2.1 in an independent study (Attn-QAT), and INT4 P would have 15 levels. Expected gain: QK is half the attention matrix work -> at most ~1.33x over all-8-bit, only once VALU is no longer the limit.
B. Linears/experts: W4A8 (4-bit weights decoded to the INT8 grid) = memory/streaming saving only, 7.3% per-layer weight error (C022); W4A4 (native INT4 math) = up to 2x on ~30% of a 540p step, but 15-19% per-layer error on CPU (C022) -> only with error correction (Hadamard g64 activation scales, activation-aware low-rank branch) and model-level proof.
C. Same rules: audio+text tokens stay in the high-precision lane; every 4-bit choice judged at model level against the bf16 floor, audio first.

## Operator decision (2026-11-28, late): INT8 attention accepted
- "Those errors are more than acceptable": INT8 attention (measured ~1.6% per-kernel error on flat inputs, ~4% on peaky inputs; equal to comfy-kitchen's) is the DEFAULT for video queries. bf16 kernel stays for audio+text queries (cheap insurance for the audio-first priority) and as the reference tier.
- 4-bit numbers (INT4 QK, W4A4) are larger and get their own call once measured on real data.

## Attention status (2026-11-28, late)
- Default tier: INT8 v5 + Hadamard-128 prep for video queries (C045, C046); bf16 v2 lane for audio+text queries; INT4-scores tier exists but parked (C047: +8% speed, 4-9x error).
- Next for attention: fuse prep (norm+RoPE output -> rotate/quantise, V transpose) into the QKV epilogue; reduce per-score arithmetic; batch the CFG pair; replay mid-trajectory dumps (s05, s09) when the CPU run finishes.
- Then: G2-G4 (runtime + streaming, collectives, W8A8 dense + grouped expert GEMMs; W4A4 linear test rides on the GEMM kernels).

## 4-bit exploration: status and what is left (2026-11-28, late)
Done: weight-only 4-bit quantiser floor on real weights (C017, C020, C022: 7.3-8.8% per layer; scalar quantisers near their limit); weight-space low-rank correction ruled out (C024); INT4 attention scores built and measured on real data (C047: +8% speed, 3-9% error -> parked); native INT4 GEMM core speed (C049: 1.85-2.04x INT8, bit-exact).
Left on the table, in order of value:
 1. End-to-end tolerance of ANY 4-bit choice (trajectory-level, audio first). Needs the GPU engine. Everything so far is per-layer / per-kernel error.
 2. W4A4 linears/experts accuracy on REAL activations (CPU engine dumps or GPU engine), incl. which layers/modalities tolerate it (video tokens only; audio/text lane stays high precision); mixed W8A8/W4A4 per layer.
 3. Error correction with real activations: GPTQ-style rounding for 4-bit weights (expert-balanced), activation-aware low-rank branch; PTQD-style bias correction of the systematic part.
 4. 4-6-bit RESIDENT experts as an alternative to RAM streaming (W4A8 17 GB/GPU, W6A8 23.8 GB/GPU at INT8 speed): depends on measured H2D/collective contention (E8e).
 5. INT4 attention scores again only if the per-score softmax arithmetic is cut substantially.
Not worth pursuing: 4-bit P/V in attention (no FP4 on RDNA4; literature shows visible degradation), sub-4-bit.

## GEMM / expert kernels status (2026-11-28, night)
- Dense W8A8 linear: done (C050), native beats comfy-kitchen end to end in 7 of 8 cases. Expert pipeline v1: done (C051), ~50x the fork's Triton kernel on this card.
- Next kernel work, by value: (1) fused per-tile expert pipeline with per-(row, 256-group) activation scales to keep hid on-chip (memory traffic is ~half of expert time); (2) cheaper SwiGLU epilogue; (3) router + top-6 + counting sort on GPU (routing is still host-side in the benchmark); (4) bf16/fp32 lane variants of the same kernels for audio+text tokens; (5) W4A4 mode (iu4 flag exists in the dense kernel).
- Then G2/G3: runtime (memory pools, streams, expert streaming from pinned RAM), custom P2P collectives, and the full TP4 layer.

## Expert kernel status (2026-11-28, late night)
- Fused expert kernel built and validated (C052): 6.53 ms per head-sequence at 540p, no large scratch buffers; it is the engine's expert path. Staged v1 pipeline kept as a cross-check.
- Remaining kernel list: router + top-6 + counting sort on GPU; bf16 lane variants for audio/text tokens; fuse rotq8 into producers; then runtime (G2) and collectives (G3).

## Operator decision (2026-11-28, late night): 8-bit first
- Make the model work end to end on the best 8-bit strategy we have (INT8 weights as published; INT8 attention with rotation; W8A8 dense linears; fused W8A8 experts; bf16 lane for audio/text). 4-bit (INT4 math, FP4/MXFP4 storage, error correction) is deferred to a later, deeper study (C047, C049, C053 hold the findings so far).

## Status 2026-11-28 (end of day)
- Routing on GPU done (C054). Runtime experiment E9 done: expert streaming is free at 540p on 4 GPUs; composite per-layer kernel time ~182 ms per GPU (C056). Sampler math verified against the fork (C055); end-to-end latent comparison is not usable for validation (chaotic sensitivity).
- Next (G2 continued, "make it work" on 8-bit): (1) remaining layer kernels: RMSNorm (modality-aware), hyper-connections (logits, sinkhorn, branch input, connect), interleaved SwiGLU, per-head qk-norm + RoPE + INT8/rotation prep for attention, gates, adapters; (2) host weight store (engine layouts, pinned) + layer streaming; (3) full forward on ONE GPU with per-layer streaming, validated layer by layer against CPU-reference dumps at 4,915 tokens; (4) G3: P2P collectives and the TP4 split; (5) sampler loop on GPU, VAE/text encoder hand-off, first 540p clip.

## Layer kernels status (2026-11-28, layer kernels done)
- Every stage of a layer runs on the GPU and is validated stage by stage against CPU dumps of real data on a MoE layer (20), a modality-dense layer (0) and both adapters (C057). Harness: engine/hip/layer/layer_test.hip; CPU dump tool: engine/ref/tools/magi2_layer_dump.cpp.
- Glue (hyper-connections, norms, RoPE, quantisers) is memory-bandwidth bound; fused sweeps bring it from 54 ms to 24.5 ms per layer at 540p on one GPU (C058): mhc_step, bin_rotq8, qk_prep_i8, SwiGLU7 in the GEMM epilogue.
- Per-(row, 256-group) INT8 activation scales are the default on every linear (C059): halves the error of the output projection and merge linears, -25% on a whole layer's audio error in the dense layers, costs ~22% of dense-GEMM speed (~3% of a clip, modelled).
- Defaults now: mHC logit weights as 2 bf16 parts; group scales everywhere; INT8 + Hadamard-128 attention with fused q/k prep; fused W8A8 experts with GPU routing.
- Clip-time model after this step: 182 ms/layer/GPU composite (C056) + ~6 ms glue per GPU (C058, token-split four ways, modelled) + ~3% for group scales -> still ~12-13 min per 100-step 540p clip before collectives; nothing here is measured end to end yet.
- Next: (1) host weight store in engine layouts (pinned RAM) + per-layer streaming; (2) full forward on ONE GPU, validated layer by layer against CPU dumps at 4,915 tokens; (3) G3: P2P collectives and the TP4 split; (4) sampler loop on GPU, refiner, text encoder / VAE hand-off, first 540p clip; (5) bf16 lane for audio/text queries in attention.
- Kernel follow-ups (not blocking): mhc_step arithmetic (7.2 ms vs 5.1 ms bandwidth floor); merge the last connect of a forward with the post-adapter rms; V prep for attention still reads V twice.

## Single-GPU engine status (2026-11-28, night)
- engine/hip/rt/engine1.hpp runs a full forward on one GPU, validated layer by layer against the CPU reference at 4,915 tokens (C060). Expert banks are uploaded raw and repacked on the device; next layer's experts load asynchronously; cond/uncond layouts can be switched (set_layouts/use).
- 540p forward on one GPU: 22 s wall, 18.4 s kernels; attention 62%. Updated clip model: ~15 min per 100-step 540p clip with ideal TP4 (before collectives), ~31-37 min on 2 GPUs with one CFG branch each.
- Not yet run after the last edit: forward_test validation with the async loader + layout switching (bench mode ran fine).
- Next: (1) rerun validation; mid-trajectory validation (dump tool has a traj_step argument); (2) host sampler (UniPC + dual CFG, as ref/tools/magi2_sample.cpp) driving the engine -> first GPU clip at 256x144, then 540p on 2 GPUs; (3) attention speed (62% of time) and the bf16 lane for audio/text queries; (4) P2P collectives + TP4.
- Disk is at 95% (45 GB free). Safe to delete: runs/fwd_dump/states_256x144_s0.f32 (9.9 GB, after validation), runs/fwd_dump/L00.safetensors and L20.safetensors (duplicates of runs/layer_dump).

## First GPU clips (2026-11-28, late night)
- Validation repeated on the final engine build and on a mid-trajectory step (C061): the 8-bit GPU engine deviates from fp32 like the official bf16 numerics do (video 4.6% vs 4.4%, audio 1.5% vs 1.2%).
- rt/sample_gpu.hip samples on one or two GPUs (bit-identical); scripts/gpu/decode_gpu.sh decodes video + audio on a GPU with the fork's VAE; oracle/contact_sheet.py makes PNG contact sheets.
- 256x144 / 10 steps GPU clip matches the CPU fp32 clip in content and quality (runs/barista_256x144_10steps_gpu.mp4 vs _fp32.mp4).
- 540p / 100 steps: barista on GPUs 0+1, piano on GPUs 2+3, 22.6 s per step -> ~38 min each (results/gpu_sample_896x512_100steps_*.txt). Base gear only; the refiner is not implemented.
- Next, in order of value: (1) operator listens to / watches the 540p clips; (2) 4-GPU split v0 with host-staged gathers (DESIGN-NOTES): 37 -> ~23 -> ~15 min per clip; (3) attention kernel (62% of time) and the bf16 lane for audio queries; (4) refiner + text encoder on GPU; (5) batch the CFG pair so expert banks upload once per step.
- Leftovers the operator may delete: engine/hip/rt/core (84 MB), engine/hip/gemm/core, gemm_i8_prof, *.hipfb, moe_i8_prof; runs/fwd_dump/states_256x144_s0.f32 (9.9 GB, now holds the step-5 states; only needed to re-run forward_test), runs/fwd_dump/L00.safetensors + L20.safetensors (duplicates), runs/barista_256x144_10steps_gpu2.safetensors (identical to _gpu).

## Final phase (operator requirement, 2026-11-28): engine API + job server. Do this LAST, after the engine itself is done.
Requirements as stated by the operator:
- An API for the engine.
- A server that queues jobs and reports the queued jobs with their metadata ("references and all", the user ID that queued each job, and so on).
- Fairness: users are interleaved with one another so they get equal access to the engine.
Notes for when we get there (reasoning, nothing built):
- The engine already has the shape this needs: a C++ core behind a narrow interface (DESIGN-NOTES D1), and the sampler lives on the host, so a job's whole state between steps is its latents plus two previous predictions (tens of MB). Jobs can therefore be paused and resumed at step boundaries, which lets the scheduler interleave users at step or job granularity without losing work. Keep it that way: no job state hidden inside device buffers across steps.
- Open questions to settle then, not now: scheduling unit (whole job vs time slice), what "references" a job carries (prompt, seed, settings, input media, caller's own IDs), persistence of the queue across restarts, authentication, how GPU profiles (H3 ComfyUI / DeepSeek / this engine) are arbitrated.

## 540p clips done (2026-11-28, 19:45)
- Two 100-step 540p clips sampled and decoded on the GPUs (C061 addendum): 22-23 s per step, 37-38 min per clip, two clips at once. Video follows the prompts and is clean; audio needs the operator's ears (piano clip is quiet and has little above 1 kHz).
- Throughput today without any cross-GPU work: 2 clips per ~38 min on the box.

## 4-GPU split done (2026-11-28, night)
- engine/hip/rt/engine4.hpp splits one forward across the four cards (rows for row-wise work, heads for attention and experts, four host-staged exchanges per layer). Bit-identical to the single-GPU engine (C062). 5.5-5.6 s per 540p forward, 11.1 s per step -> about 18.5 min per 100-step clip (was 38), 12.4 GB VRAM per card.
- rt/sample_gpu.hip accepts gpus "0,1,2,3". The expert cache and page-locked host store exist as switches but are off (no gain once the upload stream is non-blocking).
- API contract with the ai-tlt side is written down in docs/api-contract-mobvision.md (ComfyUI-compatible subset, one worker for the whole box). Still the last phase.
- Remaining speed levers, in order: (1) attention kernel (about half of the forward); (2) exchanges (24%): INT8 payloads for the two row exchanges, ring of direct card-to-card copies, interleaving the two guidance forwards; (3) glue arithmetic (mhc_step above its bandwidth floor).
- Remaining functional work before a service: text encoder on the box (prerequisite for free-text prompts), refiner to 1080p, bf16 lane for audio queries (quality), MAGI profile in the gpu-profiles switcher, then the server.

## Speed round on 4 GPUs (2026-11-28, late night; C063)
- Operator: attention kernel and 4-GPU speed first; reference images wanted afterwards (see docs/api-contract-mobvision.md for what they need).
- Done: guidance pair interleaved on the four cards (9.0 s per step instead of 11.0); attention v7 for video queries (+3-6% on the attention stage in the engine), v6 kept for audio/text queries; padding-key fix; exchanges cannot be made faster, only hidden (now they are).
- Found: real attention is dense (key skipping is a dead end); card 0000:43:00.0 throttles at 113 C under sustained 4-GPU load with fans at ~75%. Fan policy is the operator's decision.
- Where a step's 9.0 s goes now (per card, both sequences): attention ~5.0 s, routed experts ~1.4 s, linears + glue ~2.1 s; exchanges are almost fully hidden.
- Next candidates for speed: cooling (the hottest card sets the pace, ~5%); expert kernel; attention arithmetic (incremental). Bigger steps change what is computed: guidance only on part of the trajectory, fewer steps, the distilled model.
- Then, in the agreed order: text encoder on the box, reference images, refiner, server.

## Text encoder and reference images (2026-11-28/29, night; C064, C065)
- Operator: "go ahead with the text encoder then reference images".
- Text encoder on the box, our own C++ on the CPU (fp32, exact INT8 weights): tokenizer identical to the fork on 8,089 strings, embeddings at cosine >= 0.99998 on the 26 reference prompts, 2-4 s per prompt (25 s for the 429-token negative prompt, cached). Structured (JSON) prompts are flattened as SandAI does. No VRAM used.
- Finding: SandAI's "CJK isolation" pattern also isolates ASCII '0'..'U' (digits, capitals A-U); the model's own pipeline does this, so we reproduce it (C064).
- Reference images (image-to-video, 1..N images addressed as <Figure k>): implemented in the CPU reference, the single-GPU engine and the 4-GPU engine; validated against the fork (tiny), per layer on GPU, bit-identical across 4 GPUs; first image-to-video clips made. +5% step time per 896x512 reference.
- Bug found and fixed on the way: cross-card deadlock in the shared expert slots of the interleaved guidance pair (C065). Every clip made before the fix was at risk of hanging under host load.
- One entry point until the server exists: scripts/generate.sh <name> <prompt> [--image ...] (text encode -> image encode -> sample on 4 GPUs -> decode).
- Still PyTorch (fork's code, oracle image): the image encoder (Wan 2.2, 4.5 s on CPU) and the two decoders (~20 s on a GPU).
- Open: GPU offload of the text encoder's matrix products (designed in C064; matters for long structured prompts), SandAI's full prompt renderer pe_markdown.py (source now cached in docs-cache/sandai-src; not ported), refiner to 1080p, MAGI profile in gpu-profiles, the server.

## Job server (2026-11-29; C066)
- Operator: "can we pack all this in a binary format and have a real API server serve it all?"; CPU text encoding is fine as it is; hint rule to be agreed with the ai-tlt Claude; everything into a repo "ai-tlt-magi2".
- Built: engine/server/magi2d, one compiled process with the engine resident: native job API (queue, least-recently-served fairness across users, metadata, cancel, status) + the ComfyUI subset of the Mobvision contract (progress over WebSocket, history, view, upload, cleanup with the shared token, GPU telemetry). API reference docs/server-api.md. Start/stop scripts/server/.
- Verified on the live server: dispatcher-style flow with a reference image, native queue order and cancels, cleanup, restart persistence, no VRAM growth over 8 jobs, and that results differ from the command line only by the model's numerical chaos.
- Still PyTorch inside a side-process of the server: Wan 2.2 image encoder, turbo video decoder, audio decoder, MP4 muxer.
- Repository: local git repository created in /root/magi2 (branch main, weights/clips/third-party trees/build products excluded). Push to gitlab.example.lan is blocked on the server's expired self-signed certificate (needs the operator's decision).
- Open with the ai-tlt side (message sent, no answer yet): hint default (auto proposed), port / client id / graph fields, repo layout.
- To make it switchable: a "magi2" profile in gpu-profiles (Kind Containers, container magi2d created with restart "no"); not installed, it changes a production service.
- Next: refiner to 1080p (the server already keeps every job's 540p latents); native VAE stages if "everything native" is wanted.

## Refiner to 1080p (2026-11-29; C067, C068)
- Operator: "go ahead with the refiner to 1080p, later let's audit what libraries we use and map out the dependencies" (wish: no dependencies, library and Python code replaced by our own compiled code).
- Read first (fork refiner.py, SandAI refiner_data_proxy.py / inference_engine.py, the checkpoint header): 30-layer plain transformer, width 4096, 32 query heads over 8 key/value heads, block-window attention (8x4x4 blocks, radius 2) plus all text keys, no timestep input, no audio tokens; stage = trilinear upsampling to twice the latent frames, variance-preserving re-noise (signal 0.839), 5 flow-UniPC steps with shift 5 and guidance 2.0.
- Built: CPU reference (mref/refiner.hpp; 8.8e-7 from the fork's fp32 output), GPU kernels (hip/refiner/refiner_k.hpp), multi-GPU engine split by position (hip/rt/refiner.hpp), the sampling stage (rt/refine.hpp), tools refiner_test and refine_gpu, server support ("refine" on a job; POST /api/v1/jobs/<id>/refine for a finished one).
- Measured: output 0.8 % from fp32 (1 card vs the fork's dump, 4 cards vs the CPU reference at 15,085 tokens); 1, 2 and 4 cards bit-identical; 15.8-16.4 s per forward at 1080p; 172 s for the refiner stage of a server job; first refined clips looked at next to their 540p versions (finer detail, same content and timing).
- Head-to-head on one card at 128,520 tokens: the fork's PyTorch refiner 275-278 s per forward, ours 14.1 s (19.6x).
- The 1080p decode in the PyTorch decoder takes 136-176 s (it has to tile): now the longest stage (C068).
- Speed is set by the cards' temperature (2.2-2.6 GHz under the refiner's load, 3.0-3.4 GHz when lightly loaded): cooling is the lever, not software balance.
- Dependency map written (docs/dependencies.md): a job executes our binary, the HIP stack, and a Python side-process (PyTorch, Pillow, SciPy, PyAV/FFmpeg) for the image encoder, both decoders and the muxer.
- Next, proposed order: (1) native turbo video decoder on the four cards, (2) native audio decoder + resampler, (3) native image encoder, (4) image file decoding and resize, (5) own MP4 writer and a decision on the H.264 / AAC encoders, (6) own thread pool, static linking, no Python image. Also open: MAGI profile in gpu-profiles, push of the repository, hint default with the ai-tlt side, a full-size "sample + refine" job in one go (stages tested separately at full size, together at 256x144), 4-bit study (deferred).

## 2026-11-29 (later): repository pushed, contract settled, native video decoder started
- Operator approved the push explicitly: https://gitlab.example.lan/mteletin/ai-tlt-magi2 (private, created by push); added to ai-tlt as a submodule (ai-tlt commit 73a7911: .gitmodules, pointer, README row and section, following that repository's convention).
- The ai-tlt Claude answered the contract questions (docs/api-contract-mobvision.md, last section): hint default auto; a prompt that never mentions one of its images is rejected up front; POST /prompt queues instead of answering busy (magi2d 0.3, both in the live tests).
- Operator: "go ahead with the native video decoder".
## Native video decoder (2026-11-29; C069)
- Built: CPU reference (mref/turbo_vae.hpp), GPU kernels (hip/vdec/vdec_k.hpp: direct bf16 convolution, norm + activation, unpatchify to 8-bit), decoder (hip/rt/vdec.hpp: chunks over the cards), tools vdec_validate / vdec_test, server stage (magi2d 0.4), command line scripts/gpu/decode_native.sh (now used by scripts/generate.sh).
- Measured: as accurate as the fork's production path; 1080p 249 frames 12.7 s (fork 136-176 s), 540p 125 frames 1.9 s (fork 14-24 s); refining a finished full-size clip through the server 193 s instead of 351 s.
- Open on this decoder: kernel tuning (62 TFLOPS per card now), fused norm, two cards sharing a chunk (the card with three chunks sets the 1080p time).
- Next in the dependency order (docs/dependencies.md): audio decoder + resampler, image encoder, image files, MP4 writer; the H.264 / AAC question is with the operator.
## Native audio decoder (2026-11-29; C070)
- Operator: "go ahead with the audio decoder, keep the encoders as static libraries".
- Built: mref/audio_vae.hpp (Stable Audio Open decoder, CPU fp32) + mref/resample.hpp (Fourier time stretch with our own mixed-radix DFT), tools/adec_validate, server stage (magi2d 0.5: audio on the CPU while the cards decode the video), command line decode without PyTorch (scripts/gpu/decode_native.sh).
- Measured: 118 dB below the signal against the production output; 2.2 s alone, 2.4-2.9 s in the server; decode stage 3.5 s at 540p, 18.5 s at 1080p (unchanged in time; PyTorch is out of the decode stage).
- Noticed: AAC at 128 kb/s leaves the audio about 24 dB (waveform) from the PCM; bitrate / encoder are to be chosen when the encoders are linked in.
- Next (docs/dependencies.md): MP4 writer with statically linked H.264 and AAC encoders (removes Python from every job), then the image encoder and image files (reference images only).
## MP4 writer and static encoders (2026-11-29; C071)
- Operator: "AAC 256kb/s, go with removing python"; encoders stay library code, statically linked.
- Built: scripts/build_codecs.sh (x264 build 165, FFmpeg 8.1.3 with only the AAC encoder), engine/server/mp4.hpp (own MP4 writer), encode.hpp (BT.709 conversion + encoder wrappers), mp4_mux command line, magi2d 0.6 writes its MP4s in-process; scripts/mp4_check.py reads files back against their sources.
- Found and fixed: all earlier 540p MP4s had 5 s of video (25 fps) under 10 s of audio; colour was BT.601 without tags. Clips of the record re-created from their latents.
- Audio in the file: 50 dB from the PCM at 256 kb/s (33 dB at 128).
- Python is now used only for reference images (Pillow + the Wan 2.2 encoder in PyTorch): next.
## Reference images without Python (2026-11-29; C072)
- Built: mref/image.hpp (Pillow's Lanczos + the fork's letterbox), mref/wan_enc.hpp (Wan 2.2 image encoder, CPU fp32), mref/png.hpp + jpeg.hpp + imgfile.hpp (decoders, EXIF orientation), tools refenc_validate and imgfuzz, three oracle scripts; magi2d 0.7 runs the reference stage in-process and validates uploads.
- A job runs without any Python process; the server runs in the image without the Python stack (start.sh, IMAGE=magi2-dev72).
- Behaviour changes: EXIF orientation is applied (as the fork's LoadImage does); uploads that are not usable PNG / JPEG files are answered with 400 and the reason.
- Open: other image formats (asked the ai-tlt side which ones it sends), a minimal run-time image, own thread pool, static libstdc++.
## Own thread run-time, static C++ runtime, minimal image (2026-11-29; C073; magi2d 0.8)
- Operator, after the reference-image work: "please continue" (remaining dependency items 6-8).
- Built: engine/rt/threads.cpp (our run-time behind `#pragma omp`; test engine/rt/threads_test.cpp; scripts/build_threads_test.sh, build_clang_tools.sh), mref/bufpool.hpp (recycled work buffers), engine/server/build.sh (separate compile and link, static libstdc++), engine/server/runtime-image/Dockerfile + scripts/build_runtime_image.sh (image magi2-run, 277 MB), scripts/server/run_job.py.
- Result: the server binary needs libc, libm and the ROCm runtime; no OpenMP library, no Python, no shell in its image. Audio decode 1.97 -> 1.21 s and image encode 0.80 -> 0.67 s from the buffer reuse.
- Open: image formats beyond PNG and JPEG; the g++-built validation tools still link libgomp (not part of a job).
## Build instructions, standalone build image, MAGI-2 as a GPU profile (2026-11-29)
- Operator: "let's raise the server and let it running, commit and push all code and add instructions on how to build it and run it and the requirements needed on the gitlab repo"; later "install the magi2 profile and push the ai-tlt pointer too".
- Built: README sections Requirements / Build / Run / Use / Tests; engine/docker/Dockerfile.build (Ubuntu 24.04 + ROCm 7.2.4 packages; the binary and the codec libraries come out byte-identical); docs/gpu-profile.md; scripts/server/profile.sh.
- The switcher (gpu-profiles) has the profile "magi2" (settings only, no code change): stop 0.9 s, start to ready 24.3 s, an already active profile is not restarted (results/gpu_profile_magi2_install.txt). The server runs under it and is left running.
- Open: the ai-tlt side adds the model, shows a model as unavailable when its profile is not active, and offers the switch to the superadmin only (briefed; their work). Not tested here: a real reboot, a switch to comfyui / deepseek and back.
- ai-tlt side answered on image formats (2026-11-29): PNG and JPEG only, byte for byte, up to 25 MB, WebP / GIF converted on its side. Checked here: such files (up to 108 megapixels) upload in 0.3-1.4 s (results/server_large_uploads.txt). The open item "formats beyond PNG and JPEG" is closed. It is building the model entry, the graph builder and a relay for :8192; the profile switch on its side waits for the operator.
- Check after the profile installation (results/server_check_after_profile_install.txt): a repeat of a validated job is byte-identical; a reference-image request that falls apart at 10 steps (dark scene from about 4 s) gives the intended clip at 100 steps with the same seed. Open: the lowest usable step count (the API accepts 10-100; only 10 and 100 were compared). Operator: experiment clips go to /var/repository/magi2 (run_job.py does it).
- First job from the ai-tlt side (2026-11-29 20:24-20:33, results/first_app_side_job.txt): the generation worker sent a 6 s, 100-step job with one reference image through its relay; done in 8.2 min without warnings, fetched and cleaned up by the worker. The ai-tlt side pushed its MAGI-2 work the same evening (operator's go relayed). Its superadmin profile switch is not built (not approved there).
- Step ladder (results/steps_ladder.txt): the same reference-image request and seed at 10 / 20 / 30 / 50 / 100 steps. 10 falls apart; 20 and up hold together, with richer background as steps rise (213 s at 20 steps, 997 s at 100). One request, one seed; audio levels only. The ai-tlt UI range of 20-100 is consistent with it.
