# MAGI-2 on 4x R9700 - research table (started 2026-11-28)

Status key: VERIFIED (seen in code/data here), REPORTED (web source, not checked), INFERRED, UNTESTED.

## Checkpoint facts (VERIFIED from safetensors headers, appmana/MAGI-2-preview-int8 @ 14bd0983)
| Item | Value |
|---|---|
| Total transformer | 115.55 GB, 2695 tensors, 40 layers |
| Routed experts (moe_mlp gate/up/down) | 109.96 GB = 95.2% |
| Attention / shared experts / dense MLP / other / router | 1.82 / 1.70 / 1.64 / 0.31 / 0.11 GB |
| Stored dtypes | I8 weights + F32 per-output-channel scales, BF16/F32 for norms etc. |
| Quant scheme (README) | Hadamard rotation (group 256) then per-channel INT8; "comfy_quant" marker per tensor |

## Compute format options
| Option | Weights | Activations | Math unit | Peak vs BF16 (spec) | Evidence on gfx1201 | Status |
|---|---|---|---|---|---|---|
| A. W16 reference | BF16 | BF16 | BF16 WMMA | 1x (191 TFLOPS) | works everywhere | known |
| B. W8A16 / W4A16 (dequant then BF16 GEMM) | INT8/INT4 | BF16 | BF16 WMMA | ~1x compute, saves memory | vLLM RDNAHybridW4A16 kernel (gfx11/12), no numbers | REPORTED |
| C. W8A8 native INT8 GEMM | INT8 | dynamic INT8 | INT8 WMMA | up to 2x (383 TOPS) | comfy-kitchen HIP int8_linear, gfx1201 in manifest, tuned on R9700 (see update) | VERIFIED in source, UNMEASURED |
| D. W4A8 | INT4 | INT8 | INT8 WMMA (INT4 unpacked to INT8 in registers) | up to 2x compute, 4-bit capacity | llama.cpp Q4_x MMQ does exactly this (Q4 weights x Q8_1 activations) | REPORTED, strong lead |
| E. W4A4 native INT4 GEMM | INT4 | INT4 | INT4 WMMA | up to 4x (766 TOPS) | AMD WMMA guide lists INT4 fragments; no framework seen using it on RDNA4 | UNTESTED; quality risk (needs SVDQuant-style low-rank branch) |
| F. FP8 | FP8 | FP8 | FP8 WMMA | up to 2x | needed community patches; TE rejects gfx1201 | REPORTED, poor |

## Why native low-bit math might pay off here
- Video diffusion is compute-bound (tens of thousands of tokens per layer), so unlike LLM decode the only speed lever is matrix-unit throughput. Dequant-to-BF16 caps at 1x; INT8/INT4 WMMA is the only route past it. INFERRED.
- ConvRot (Hadamard rotation) is a W8A8/W4A4-style technique: rotation flattens activation outliers as well as weights, which is what makes low-bit activations viable. Need to confirm in the fork whether it quantises activations at runtime. UNTESTED.
- Existence proof: the same GPUs run INT8-WMMA kernels in llama.cpp/Strata at high utilisation.

## Caveats
- Spec peak is not achievable; llama.cpp MMQ is tuned for small matrices. Real INT8 vs BF16 ratio on large shapes is unknown. UNTESTED.
- Dynamic per-token activation quantisation + Hadamard transform add memory-bound passes; fuse them.
- W4A4 quality on a 100-step diffusion loop is the biggest risk; start with W4A8.
- Triton on AMD may not expose INT8/INT4 WMMA (iu8/iu4) well; likely needs HIP kernels, possibly reused from ggml (mmq / mul_mat_id for MoE).
- Design constraint to consider: store 4-bit weights in a ggml-compatible block layout so existing HIP MMQ kernels can be reused.

## Open tasks (CPU/web only)
1. Read the fork (hiddenswitch ComfyUI): does its int8 ConvRot path quantise activations and call an int8 GEMM, or dequantise? Which kernel on ROCm?
2. Read ggml-cuda mmq.cuh / mul_mat_id for RDNA4 INT8 WMMA tile config; judge feasibility of exposing as a torch op.
3. kyuz0/amd-r9700-comfy benchmarks for any INT8/FP8 diffusion numbers.
4. 4-bit sensitivity analysis on CPU (weights first, then output error with real activations).

## Sources
- https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html
- https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/
- https://github.com/ggml-org/llama.cpp/pull/17156
- https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900
- https://github.com/ROCm/TransformerEngine/issues/359
- https://github.com/ROCm/rocm-libraries/issues/7192
- https://rocm.blogs.amd.com/artificial-intelligence/kimi-k2.5-w4a8/README.html
- https://docs.vllm.ai/en/latest/api/vllm/model_executor/kernels/linear/mixed_precision/
- https://huggingface.co/appmana/MAGI-2-preview-int8

---
# UPDATE 2026-11-28 - code reading (all CPU, nothing executed)
Repos read (shallow clones under /root/magi2/src, never run):
- fork: hiddenswitch/forks-pip-and-uv-installable-ComfyUI master @ b7e50fb0 (2026-11-21), pins comfy-kitchen==0.2.42
- comfy-kitchen: Comfy-Org/comfy-kitchen HEAD @ 4d0a9966 (2026-11-27); 0.2.42 py wheel sha256 verified against fork lockfile

## Findings (VERIFIED = read in source; AUTHOR-CLAIM = comment/doc in source, not reproduced by us)
| # | Finding | Evidence | Status |
|---|---|---|---|
| 1 | Our checkpoint is format `int8_tensorwise` + `convrot:true`, group 256; MoE banks carry `num_experts: 3072`, top_k 6 | comfy_quant tensors read from our shards (480 dense, 108 expert) | VERIFIED |
| 2 | Fork gates native INT8 matmul on `supports_int8_compute`; AMD returns True if comfy_kitchen HIP backend `has_wmma()`; otherwise a dequantizing fallback is used | fork comfy/model_management.py:2804, comfy/ops.py:2726 | VERIFIED |
| 3 | HIP backend lists gfx1200 and gfx1201 under `wmma_gfx12`; README table "RDNA4 ... WMMA + fp8, all HIP-supported kernels" | backends/hip/architectures.json, README L137 | VERIFIED |
| 4 | Kernels issue native gfx12 instructions: wmma_i32_16x16x16_iu8, wmma_i32_16x16x32_iu4, fp8/bf8, bf16, f16. Does NOT call hipBLAS/hipBLASLt (avoids the Tensile gfx1200-vs-1201 issue) | backends/hip/mma.h L175-252, __init__.py docstring | VERIFIED |
| 5 | Existing ops: int8_linear (+modulated/rms variants), convrot_w4a4_linear (native W4A4), w4a8_int8_linear (grouped INT4/INT6 decoded to INT8 grid then INT8 GEMM), int8 sage attention, Hadamard/convrot quant kernels | ops/*.hip, hip/__init__.py __all__ | VERIFIED |
| 6 | Fork already defines formats convrot_w4a4, asym_w4a8_int8 (4-bit), w6a8_int8 (6-bit) | fork comfy/quant_ops.py:634-660, ops.py:1872 `_GROUPED_INT8_FORMATS={"asym_w4a8_int8":4,"w6a8_int8":6}` | VERIFIED |
| 7 | HIP extension builds from source automatically on ROCm; `COMFY_HIP_ARCHS=gfx1201 pip install .` | setup.py, README L196 | VERIFIED (not built here) |
| 8 | INT8 GEMM kernel tuned on "R9700, ROCm 10.1": 1590 ops/CU/clk vs peak 2048 (78% of INT8 peak), 7-10% ahead of previous kernel on model rows M 1024-41713 | gemm_int8.hip L319-350 comments | AUTHOR-CLAIM |
| 9 | Authors wrote this for H3-sized shapes on the R9700 (same hardware class as ours) | same comments | AUTHOR-CLAIM |

## Reasoning from these
- 2048 INT8 ops/CU/clk x 64 CU x ~2.9 GHz ~= 380 TOPS = AMD's dense INT8 spec; BF16 is half of that per clock. If #8 holds, INT8 GEMM would be ~2.4x BF16 peak at best. INFERRED, unmeasured.
- Option C (W8A8) is likely already what the fork does for our checkpoint on ROCm, if the extension is built and has_wmma() is true. The "dequantize" story from the first research round applies only to the fallback.
- Options D/E have kernels in the library. Whether any checkpoint exists: none known for MAGI-2; we would produce one (quantization script + calibration). Grouped MoE handling for 4-bit (`_GROUPED_INT8_FORMATS`) exists in the fork; how the 3072-expert bank is dispatched (loop vs grouped kernel) is NOT yet read.

## Still unread (CPU/web, next)
1. fork comfy/ldm/magi2/model.py MoE forward: per-expert loop? batching? how experts hit int8_linear / w4a8 kernels
2. fork ops.py L2487 grouped-int8 path (scale.ndim==3) and L2328-2400 quantized forward (activation quantization, convrot on activations)
3. tests/test_hip_wmma.py, test_hip_convrot_perf.py: what is validated on gfx1201
4. scripts/convert_magi2.py + comfy/ldm/magi2/convert.py: how 4-bit would be produced; AsymW4A8 codebook format (w4a8_codec.h)
5. quality evidence for W4A8/W4A4 on diffusion (convrot_w4a4 paper, SVDQuant), ConvRot paper itself
6. issues/PRs on comfy-kitchen HIP and on the fork mentioning gfx1201 failures

## Experiments for the GPU phase (NOT RUN; Strata must be stopped first - needs your confirmation)
E1. Build comfy-kitchen HIP for gfx1201 in an isolated venv/container; run its own tests/test_hip_wmma.py + test_hip_convrot_perf.py. Pass/fail only.
E2. GEMM microbench on one GPU at MAGI-2 shapes (3072x9216, 3072x8192, expert up/down) at M=1k/8k/40k: BF16 vs INT8 (hip int8_linear) vs W4A8 vs convrot_w4a4. Gives the real ratio vs the 78%/2.4x claims.
E3. Numerical check: int8_linear vs BF16 dequant reference on real layer weights (error budget).
E4. One MoE layer forward at realistic token count: time + peak memory, 3072 experts top-6.
E5. Memory clock behaviour under load (perf level stays high?) and power/thermals.
E6. Only after E1-E4: full-model load on 4 GPUs.

---
# UPDATE 2 2026-11-28 - MoE forward read (fork master b7e50fb, comfy/ldm/magi2/model.py)
| # | Finding | Evidence | Status |
|---|---|---|---|
| 10 | Experts are a "multi-head MoE": x is [tokens, heads, d_head]; each head has its own experts (3072 = heads x experts/head); tokens are sorted per expert and run through fused Triton kernels (gate+up+SwiGLU7, then down), not through comfy-kitchen HIP ops | model.py L1178-1330, kernels L237-466 | VERIFIED |
| 11 | The expert kernel is WEIGHT-ONLY int8: loads int8 weights, `.to(tl.bfloat16)`, then two bf16 `tl.dot` per tile (x_hi and x_lo, a bf16 hi/lo split of the Hadamard-rotated fp32 activation), applies per-channel scale afterwards. So expert compute runs on BF16 units at 2x the matmul work. No INT8 or INT4 matrix instructions are used for experts | model.py L318-338 | VERIFIED |
| 12 | Routed experts are 95% of weights. Their share of FLOPs per token is NOT yet computed (dense/shared parts are per-modality, experts top-6 per head) | - | TODO |
| 13 | Dense layers: format int8_tensorwise has quantize_input False in QUANT_ALGOS, but a dispatch handler `_handle_int8_linear_tensorwise` routes F.linear(QuantizedTensor weight) to comfy_kitchen::int8_linear with online convrot activation rotation + dynamic rowwise INT8 activation quant (i.e. W8A8). Which of the two paths (ops.py weight_only_quant branch vs. dispatch) actually executes for MAGI-2 dense layers is unresolved | ck tensor/int8.py L396-420, fork ops.py L2272-2290, L2383 | PARTLY VERIFIED |
| 14 | `--stream_heads`-style path copies each head's experts to the device once and chunks tokens: the code is built for offload/streaming of expert banks | model.py L1193-1211 | VERIFIED |

## Consequence
- The speed lever for experts is a NEW kernel: grouped (per-expert) GEMM using iu8 (W8A8) or W4->INT8 (W4A8) WMMA instead of bf16 dots with hi/lo. The building blocks exist (gemm_wmma.h tiles, mma.h iu8/iu4, w4a8 decode in w4a8_codec.h) but no grouped-MoE HIP kernel was found (grep for grouped/expert in hip sources only matched na3d, launchers, w4a8_dequant, dlpack). 
- Replacing hi/lo with a single INT8 activation quantisation changes numerics: the authors chose hi/lo deliberately (precision). Must be validated on output quality, not only on layer error.
- Even without new kernels, 4-bit weights (a W4 -> bf16 dequant inside the existing Triton kernel) would cut expert weight memory to ~half with unchanged compute: a capacity win, not a speed win.
- Triton kernels target gfx1201 through the Triton AMD backend; their compile/run on this stack is UNTESTED (experiment E1b).

---
# UPDATE 3 2026-11-28 - architecture + FLOP model (scripts/flops_model.py, results/flops_model.txt)
## Architecture (VERIFIED from shard headers + fork model.py)
- 40 layers, hidden 3072, 24 attention heads x 128 (full MHA, qkv 3072->9216), attention sinks, per-token gate; 4 residual "streams" (hyper-connections, mhc_*)
- Layers 0,1,38,39: modality-dense (3 copies video/audio/text; MLP 3072->16384 gate+up, 8192->3072 down)
- Layers 2..37 (36): MoE. 12 routed heads; each head takes a 256-wide slice of the token, picks top-6 of 256 of ITS experts (3072 experts/layer). Expert = gate/up 256->1280, down 1280->256 (tiny K=256, which equals the ConvRot group). Plus shared expert (1280), modality-specific shared expert (3 copies), split/merge linears
- Attention is FULL over all packed tokens (video + audio + text + refs); no windowing seen in the code
- MACs/token/layer: routed experts 70.8M, attn linears 37.7M, shared+modality shared 23.6M, split/merge 18.9M. Sum x layers ~= the "6B active" claim (consistent)
## FLOP model results (ASSUMPTIONS: token count = (frames-1)/4+1 latent frames x (W/16 x H/16), 125 frames; CFG factor 1; full attention)
| Size | tokens | TFLOP/step | attention share | routed experts share | rest of linears |
|---|---|---|---|---|---|
| 448x256 | 15.1k | 290 | 39% | 26% | 35% |
| 640x480 | 39.2k | 1215 | 62% | 16% | 22% |
| 1280x720 | 116k | 7975 | 83% | 7% | 10% |
Relative step time at peak rates (as-coded = 1.00; INT8 = 2x BF16 ideal / 1.5x pessimistic), 640x480:
- experts without hi/lo (single bf16 pass): 0.84-0.85
- experts INT8 W8A8: 0.77-0.80
- INT8 (sage-style) attention QK only: 0.85-0.91 on its own
- experts INT8 + INT8 attention: 0.62-0.70  (i.e. ~1.4-1.6x)
## What this says
1. The biggest lever at realistic sizes is ATTENTION, not the experts. Share grows with resolution. Any real plan needs a measured attention throughput on gfx1201 (flash/aotriton vs HIP sage-int8); attention efficiency on RDNA4 is probably lower than GEMM efficiency, so its share of TIME is likely even larger than its FLOP share. UNMEASURED.
2. Expert INT8 math is worth ~15-25% of step time (not 2x), mostly from removing the hi/lo double dot (~16%) and a bit more from INT8 rate.
3. 4-bit helps capacity only; for speed bits-per-weight is irrelevant until weights stream (see 4).
4. HYPOTHESIS (INFERRED): per forward, essentially all 110 GB of expert weights are touched (39k tokens x top-6 over 256 experts per head). The fork already has a head-streaming path (stream_heads). Streaming INT8 experts from the 251 GB host RAM to 4 GPUs = ~27 GB/GPU/step; at PCIe ~25-50 GB/s that is ~0.5-1 s vs ~3+ s compute (rough). If that overlaps with compute we may not need 4-bit for capacity at all; 4-bit would then shrink the stream. Needs PCIe topology + bandwidth measurement.
5. Parallelism: tensor parallel over PCIe moves S x 3072 activations several times per layer (rough ~1-2 s/step of traffic at 39k tokens, vs ~3 s compute); pipeline parallel leaves GPUs idle for a single clip. If the model uses classifier-free guidance, running cond and uncond on separate GPU groups needs no communication. Whether MAGI-2 uses CFG/how many forwards per step: NOT YET READ.
## Confidence notes
- Token-count mapping and CFG factor are assumptions. Peak-rate ratios ignore efficiency (unmeasured).
- The "as-coded" baseline assumes dense linears run W8A8 (item 13 unresolved); if they dequantise instead, INT8 savings on the dense part are larger than shown.
