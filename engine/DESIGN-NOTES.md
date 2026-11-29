# Engine design notes (draft, nothing built yet)
Goal: a compiled, low-level inference engine for 4x R9700 (gfx1201, PCIe 4.0 x16, no peer fabric) aimed at maximum throughput for MAGI-2 first, reusable for other models (e.g. MiniMax H3). Everything documented as we go.

## Decisions pending (need operator)
D1 Host language: C++ for the runtime (scheduler, DMA/streaming, graph launch, kernel loading) vs .NET 10 orchestration over a C ABI.
   Reasoning only: HIP/RCCL/rocprof tooling is C/C++-centric; P/Invoke cost is negligible against ms-scale kernels, so .NET is viable for orchestration/API but the hot loop and debugging are easier in C++. Recommendation: C++ core with a C ABI; optional .NET front-end later.
D2 Kernel language: HIP C++ compiled offline to gfx1201 code objects (mma.h-style wrapper over WMMA builtins) vs hand-written ISA. Reasoning: start with HIP C++ and inspect ISA; drop to inline asm/builtins only where profiling shows compiler loss.
D3 Target toolchain first: ROCm 7.2 (container comfyui-rocm:h3 has 7.2.4) with a portable build, then re-validate on 10.x.

## Portability rules (so moving 7.2 -> 10.x is a rebuild, not a rewrite)
1. Never hardcode /opt/rocm. Resolve ROCM_PATH / CMake find_package(hip); 10.x moves to /opt/rocm/core and renames packages.
2. Compile kernels offline to code objects for gfx1201 and load them at runtime (hipModuleLoad / hipLibrary APIs); isolate this behind one loader.
3. Wrap all matrix-core builtins (iu8/iu4/bf16/fp8 WMMA) in one header; compiler changes touch one file.
4. Use the public HIP/HSA-stable API surface only; keep any lower-level (ROCr/KFD) access in one replaceable layer.
5. Do not depend on rocBLAS/hipBLASLt/MIOpen for the hot path (their gfx1200/1201 kernel packaging has had issues); keep them optional references for correctness tests.
6. Keep a reference path (plain HIP kernels, CPU) for every fused kernel to compare numerics.
7. Build and test in two containers: 7.2.x and 10.x; any diff is a bug report on us or on the toolchain.
8. No dependence on LLVM runtime directory layout (10.x change).

## Hardware facts to design around (see experiments/conclusions C010, C011)
- Host<->GPU ~25 GB/s per GPU each way (Gen4 x16); GPU<->GPU goes through host; 2 GPUs per IO-die quadrant.
- 64 CU, wave32, 8 MB L2 + 64 MB Infinity Cache, 32 GB GDDR6 each.

## Model-agnostic building blocks to keep generic (for H3 etc.)
weight store + streaming (pinned host RAM -> GPU), quantised GEMM/grouped GEMM, attention (int8/bf16), fused norm/rotate/quantise, scheduler/sampler loop, pipeline/tensor placement planner, profiling hooks.

---
## Decisions recorded 2026-11-28 (operator accepted recommendations)
D1 host = C++ core with C ABI; .NET 10 optional front-end later.  D2 kernels = HIP C++ compiled offline to gfx1201 code objects, drop lower only where profiling justifies.  D3 target ROCm 7.2.x first (dev image `magi2-dev72`, engine/docker/Dockerfile.dev72), keep the portability rules above, re-validate on 10.x later.

## CPU-first strategy (ROCm cannot execute on CPU; HIP-CPU is archived - C014)
Principle: prove correctness on CPU, measure performance on GPU only later. Every kernel gets a plain C++ reference implementation on CPU that defines the numerics, and the engine core talks to a backend interface (CPU reference backend and HIP backend).
What CPU can prove: quantisation schemes (INT8/W4/W6, scales, group sizes, ConvRot Hadamard), expert dispatch (sort, offsets, tile scheduling), GEMM accumulation semantics (iu8/iu4 are exact int32 math, so reference == hardware up to layout), end-to-end numerics of a layer vs the INT8 checkpoint, host runtime logic (weight streaming scheduler, memory planner, placement) against mock devices, build and ISA checks (compile-only: instruction emitted, VGPR/LDS usage, spills).
What only a GPU can prove: WMMA lane/fragment layout, race/memory-model behaviour, real throughput/occupancy, PCIe/RCCL behaviour, clocks and thermals, Triton kernel behaviour.
Order of work: (1) C++ reference ops + test vectors from real checkpoint tensors; (2) quantiser/analysis tooling; (3) engine skeleton with backend interface and CPU backend; (4) HIP kernels compiled in the dev image, ISA reviewed; (5) first GPU window verifies layout + correctness of each kernel against the CPU reference, then profiles.

---
## 4-GPU execution design (v1, 2026-11-28, from C036/C037)
Goal: all 4 GPUs busy every layer, weights sharded (never replicated), minimal VRAM; streaming from RAM later.
- Tensor parallel by heads, TP=4 (no replication): attention 6 of 24 heads per GPU (qkv column-parallel, attention local, proj row-parallel);
  MoE: 3 of 12 routed heads per GPU WITH all 256 experts of those heads (head structure makes this expert-parallel with zero token all-to-all):
  split_linear column-parallel (GPU g produces exactly its 768-dim slice), routers local, merge/shared/modality-shared row-parallel; dense MLP (layers 0,1,38,39) col/row parallel.
  => exactly 2 all-reduces of [tokens x 3072] per layer (attention branch, MLP branch); routed + shared + specific partials summed before ONE reduce (as the fork does).
- Residual mHC streams [tokens x 12288] replicated on all GPUs (per-token, cheap); bf16 for video tokens, fp32 lane for audio+text (S017).
- CFG: cond and uncond in ONE batched forward (two sequences, block-diagonal attention) -> weights read once, bigger GEMMs, one set of collectives.
- All-reduce: custom P2P ring (unidirectional ring measured 98 GB/s aggregate) overlapped with compute by chunking tokens (everything except attention core is per-token). RCCL (busbw ~18 GB/s) as fallback/oracle.
- Comm budget (reasoning): per all-reduce 1.5 x bytes / ~24 GB/s. 256x144x10s batch2 (~9.8k tokens): 60 MB -> ~4 ms, 80 per step -> 0.3 s. 480p batch2 (~78k tokens): 481 MB -> ~30 ms, 2.4 s per step vs ~3.5-5 s compute -> overlap mandatory; fp8 payload would halve it (quality to be judged against the bf16 floor).
- VRAM per GPU with INT8 weights: 28.9 GB weights + activations: fits 256x144 and probably 448x256; 480p+ needs streaming (H2D only 15 GB/s per card when all 4 stream) or lower-bit experts. Decide after the quality discussion.
- Numerics on GPU: fp32 activation math is not viable (2.3 TFLOPS); modes are bf16-activation x int8-exact weights (official-like floor), W8A8 INT8 WMMA, and the audio/text lane.
Rejected: CFG-parallel 2x2 (needs a weight replica per pair = 57.8 GB/GPU), pipeline 4 stages (one sequence at a time leaves 3 GPUs idle; 2 CFG microbatches cap utilisation ~40-67%).

## Design v2 (2026-11-28): target 540p base (official 896x512) + 1080p refiner, 720p as stretch (C040, C041)
1. Attention first: ~60-75% of a 540p step. Build our own attention kernel: INT8 Q/K (block-Hadamard), INT8 or FP8 P*V, fp32 softmax, sink folded in via LSE, block-diagonal over the CFG pair, audio/text query rows in a bf16 lane. Baseline to beat: ck int8_attention 165 TOPS-eq/GPU; target >= 250.
2. Expert streaming is core, not optional: experts live in pinned host RAM (110 GB, sharded by MoE head so each GPU streams only its own 3 heads = 27.5 GB/step at <= 15 GB/s with all 4 streaming), double-buffered per layer, partial residency planner fills spare VRAM. Keeps INT8 quality, ~7-10 GB/GPU, leaves room for refiner/text encoder/VAE co-residency.
3. Sequence-parallel residual streams (each GPU holds 1/4 of the tokens' 12288-wide state) + TP4 linears: all-gather INT8 activations (already rotated+quantised for W8A8) and reduce-scatter bf16 partials; custom P2P collectives overlapped with compute by token chunks. PCIe budget per step at 540p: ~2.7 s collectives + ~1.8 s H2D under ~6-8 s compute; measure contention (E8e).
4. W8A8 linears and grouped experts (ck baseline 1.3-1.7x bf16).
5. Refiner (dense GQA, block-window attention) and text encoder (Qwen3.5-27B INT8, TP4 ~7 GB/GPU) on the same runtime.

## Layer pipeline on the GPU (v2, 2026-11-28; kernels in hip/layer/layer_k.hpp, hip/gemm/*.hpp, hip/attn/*.hpp; evidence C057-C059)
State: x [T][4][3072] bf16 (four hyper-connection streams per token, tokens ordered video | audio | text). Updates are computed in fp32 and rounded once.
Per layer (b = attention, then MLP):
 1. lk::mhc_step<2>   connect of the previous branch (4x4 stream mix + post x branch output, in place) + row rms + mHC logits of branch b + its 24 coefficients -> coef [T][24]. The first branch of a forward runs it without connect; the last connect of a forward has no next branch (lk::mhc_connect, then row_rms + smalln_gemm for the post-adapter).
 2. lk::bin_rotq8<1>  branch input (pre-weighted stream sum) + RMSNorm x gain + ConvRot rotation + INT8, one scale per (row, 256-group) -> codes Xq (tiled) + scales [T][12]; attention side also writes the bf16 copy for the gate GEMM.
 attention: lk::smalln_gemm (gates, bf16, fp32 out) | g8::gemm_i8_v3 GS (QKV from Xq) | lk::qk_prep_i8 (q/k norm, RoPE, Hadamard-128, INT8) + aq8::vmax_kernel + aq8::quant_vt_i8 | aq8::attn_fwd_q8v5 | g8::rotq8<12,1> with the gate + gemm GS (output projection).
 MoE MLP: gemm GS (split from Xq) | per head: rt::router_scores, rt::topk, rt::route_prefix, rt::route_place, g8::rotq8<1>, moe8f::moe_fused, moe8::moe_scatter | rotq8<12,1> + gemm GS (merge) | gemm GS with SwiGLU7 epilogue (shared fc1 from Xq) -> rotq8<8,1> -> gemm GS accumulating (fc2) | same for the modality-specific expert.
 dense MLP: gemm GS + SwiGLU7 epilogue (up/gate from Xq, 16384 -> 8192) | rotq8<8,1> | gemm GS (down).
Layouts the forward must respect:
 - GEMM operands are tiled: x codes [rows/BMR][K/64][BMR][64], weights [N/256][K/64][256][64], K transposed inside each 256-group (16a+b -> 16b+a). BMR = 128 for the group-scale kernel (2x4 wave tile), 256 for the per-row kernel (4x4).
 - Modality-specific linears and norms (layers 0, 1, 38, 39; MLP pre-norm and the modality expert in every MoE layer) run as one launch per modality range; each modality's codes start on a tile boundary of its own region.
 - Small fp32 weights (mHC phi with the norm gain folded in, final linears) are stored as sums of bf16 parts: mhc_step [48][P][4][24][64], smalln_gemm [K/64][P][64][64]. Gate weights are bf16 in the checkpoint (1 part).
 - Expert weights: Wgu per expert = gate/up interleaved in 16-row tiles [10][4][256][64]; Wd [20][256][64]; router fp32 as 3 bf16 parts [3][4][256][64].
Precision switches kept as template flags (all validated): GS (group vs row activation scales), P (mHC weight parts), INT8 vs bf16 attention, f2bf rounding helper.
Engine-wide rule learnt here: outside the matrix cores every kernel on this card is limited by memory traffic, so the unit of design is "passes over the stream state per branch" (now 3), not instruction count.

## Single-GPU engine (hip/rt/engine1.hpp, 2026-11-28; evidence C060, C061)
- Engine(ck, device): build() makes the resident store (dense linears tiled + scales, mHC/norm/gate/router/adapter tensors, expert scales: 6.92 GB, 5-9 s); set_layouts() allocates work buffers for the largest token layout and use(i) switches (cond and uncond prompts have different text lengths); forward(video, audio, text, timestep) returns the velocity for video [48][Nv] and audio [64][La].
- Expert banks are not converted on the host. Per MoE layer the three raw INT8 banks (3.02 GB) go from the mmapped checkpoint to a staging buffer and gemm/repack_k.hpp rearranges them on the device (10 ms). Two kernel-layout slots: layer li uses slot li % 2 while a helper thread loads the next MoE layer on a second stream. Reason: the disk cannot hold a converted 115 GB copy and RAM cannot hold it next to the page cache.
- Uploads from the pageable mmap run at 26-28 GB/s on this machine, so no pinned staging ring was needed for one or two GPUs.
- The engine is deterministic (same latents on one or two GPUs, run to run).
- Two-GPU clip mode (rt/sample_gpu.hip, gpus "a,b"): one complete engine per card, cond forward on one and uncond on the other, no traffic between cards. The checkpoint reader is shared and not thread-safe while mapping shards, so engines are built one after the other.
- Host threads: every thread that touches an engine calls hipSetDevice(engine.dev) first (HIP's current device is per thread).

## Superseded plan (kept for the record; what was built is in the next section): 4-GPU tensor parallelism v0, reasoning from C060 timings
- Split by heads as planned (6 attention heads and 3 MoE heads with their experts per card); every card keeps the whole stream state.
- Two all-gathers per layer and sequence, each of a [T][768] bf16 slice per card (88 MB at 540p): attention output before the output projection, expert output before merge. v0 moves them through pinned host memory (download own slice, upload the other three): 2.8 GB per layer in total, a few tens of ms against ~230 ms of layer time. A direct P2P ring replaces it later if it shows up in profiles.
- Row-wise work that every card would otherwise repeat (mHC step, branch input, output projection, split, merge, shared experts: ~60 ms per layer and sequence) should be split by tokens with a gather of the result; that is the second step.
- Expected: about 13.6 s per step with the redundant row-wise work, about 9-10 s with it split (37 min -> 23 min -> 15-16 min per 100-step 540p clip). These are modelled from single-GPU stage timings.

## 4-GPU engine as built (hip/rt/engine4.hpp, 2026-11-28; evidence C062)
- SPMD: four host threads, one per card, run the same per-layer program in step; one barrier per exchange.
- Ownership. Rows: rank r holds tokens [r*T/4, (r+1)*T/4) of the stream state and runs every row-wise stage on them, per modality sub-range (each sub-range starts on its own tile boundary in the rank's tiled buffers). Heads: attention heads [6r, 6r+6) and MoE heads [3r, 3r+3); only those heads' expert banks are streamed to the card.
- Per layer: mhc_step, bin_rotq8, gates (local rows) | X1 all-gather of INT8 codes + group scales | QKV for own heads from the four sources' codes (three GEMM launches per source sub-range: q, k, v slices of the full tiled weight, N-tile offsets part*12 + 3r) | qk_prep_i8, V prep, INT8 attention (H = 6, pointer offsets) | X2 attention rows to row owners | rotq8 per head-owner slice with the local gates, written straight into the full 3072-wide tiled codes (kb0 = 12p, scale column 3p) | proj | mhc_step, bin_rotq8 | split as four N-slices, one buffer per head owner | X3 | routing + fused experts for own heads | X4 | rotq8 per slice, merge, shared and modality experts (local codes), mhc_step.
- Why the result is bit-identical to one GPU: every kernel is either row-independent (its result for a row does not depend on which other rows are in the launch or how they are tiled) or head-independent, integer sums are exact and fp32 accumulation order per element is unchanged. This is the acceptance test for any change to the split: tp4_test validate must print "TP4 == single GPU, bit for bit".
- Exchanges are host staged (download own part, barrier, upload the others'): cross-card hipMemcpy is 2.5x slower in this pattern. Host buffers are plain page-aligned memory.
- Background expert uploads need a NON-BLOCKING stream (hipStreamCreateWithFlags(..., hipStreamNonBlocking)); a default-flag stream synchronises with the default stream and serialises the upload with every kernel.
- The two guidance forwards of a step run one after the other, each on all four cards.


## Text encoder as built (2026-11-29; C064)
Files: ref/include/mref/{json,unicode_tables,qwen_tok,magi2_prompt,qwen35}.hpp, ref/tools/te_encode.cpp, assets/qwen35_tokenizer/.
- Pipeline: prompt -> (reference hint if the job has images) -> magi2_normalize_prompt (enhancer JSON -> compact text) -> QwenTok::encode (added tokens, NFC, isolation of CJK and of ASCII '0'..'U', Qwen regex, byte-level BPE; byte spans kept for "<Figure k>" pooling) -> Qwen35::forward (62 of 64 layers) -> [T][5120] fp32.
- Qwen35 keeps the INT8 checkpoint mapped and never rewrites it: every quantised linear is "rotate activations (Hadamard-256), multiply by the stored int8 rows, scale per row". All matrix products go through one replaceable function (Qwen35::lin); the default is a CPU GEMM that converts int8 weight panels to fp32 on the fly (gemm_i8w, 6x16 AVX2 kernel shared with the MAGI-2 CPU reference).
- Everything else is small and stays on the host in fp32: RMSNorms, the DeltaNet conv / gates / recurrent delta rule (one 128x128 state per value head, sequential in time), the 16 causal attention layers.
- Planned GPU backend for Qwen35::lin (not built): W8A16 as two INT8 digit planes through gemm_i8 (exact), weights uploaded raw per layer range to the four cards.
- Reuse for other models: json.hpp, qwen_tok.hpp (any GPT-2-style BPE vocabulary + regex) and the INT8-weight GEMM are model independent; qwen35.hpp covers the Qwen3.5 family by changing the constants (the fork lists 0.8B-27B configs).

## Reference images as built (2026-11-29; C065)
- Layout (mref::magi2::Layout): refs = list of latent (h, w). Row order [clip video | reference patches | audio | prompt text | one special token per reference]; the modality groups are {clip + reference rows, audio, text + special tokens}, so no kernel changed: reference rows are ordinary video rows with their own positions and timestep 0.
- Engines: `video` passed to forward is the clip only ([48][Nc]); reference rows are set once per job (Engine::set_refs / Engine4::set_refs, token-major [rows][48]); `text` carries the prompt features followed by the special tokens. Outputs cover the clip and the audio only.
- 4 GPUs: reference rows are part of the row split like any other row (each card embeds its share with the timestep-0 embedding); nothing else is reference-aware.
- Shared expert slots: see C065 for the eviction rule (begin_round / can_evict). Anything that lets several sequences share a card's rotating weights must keep that rule.

## Job server as built (2026-11-29; C066)
- engine/server/magi2d.hip is one translation unit on top of engine4.hpp, sampler.hpp and the mref text encoder; http.hpp is the only other piece. Build: engine/server/build.sh (hipcc -fopenmp -march=native). Run: scripts/server/start.sh (image magi2-oracle, because the VAE side-process needs the Python stack).
- Life cycle: VAE side-process is forked first (before any HIP call or thread), then the HTTP server answers while a loader thread maps the text encoder, encodes or loads the default negative prompt and builds the four residents; g_ready gates the job calls.
- Per job (worker thread): text encode -> reference encode (side-process) -> Engine4::clear_layouts / set_layouts / set_refs -> unipc::run with forward_pair -> clear_layouts (frees ~5.5 GB per card so the decoder has room) -> write latents -> decode + mux (side-process). Cancel is checked between sampler steps.
- Scheduler state (queue, running job, history) lives under one mutex; job fields the API reads are written under it. History is rewritten atomically after every finished job.
- Engine changes made for the server: per-context device allocations are recorded (g_alloc_log) and freed in ~Ctx4, Shared4 frees its host staging, Engine4::clear_layouts(); the sampling loop moved to rt/sampler.hpp (sample_gpu output unchanged bit for bit).
- Adding a model later: the HTTP layer, scheduler, job object and VAE side-process protocol are model independent; a second model needs its own run_job and parameter checks.

## Refiner as built (2026-11-29; C067)
Files: ref/include/mref/refiner.hpp (CPU reference), hip/refiner/refiner_k.hpp (kernels), hip/rt/refiner.hpp (engine), hip/rt/refine.hpp (stage), server/magi2d.hip (stage 5 of a job).
- Unit of layout: a TILE of 128 row slots = one attention block (8x4x4 latent positions; valid positions first, phantom slots after). A GEMM row tile, an attention query block and a key tile are the same thing, so no gather happens anywhere. Phantom slots are computed like rows, never used as keys (per-tile valid count), never read back, and excluded from the V maxima.
- Order of tiles: g = (column * nbt + bt) * ncr + cr, column = block index along the longer spatial axis. Four PARTS = contiguous ranges of that order with equal estimated cost (row-wise work + attention over the tile's window); a card owns 4, 2 or 1 consecutive parts. Its key tiles are the contiguous range from two columns before its first tile to two columns after its last one; the pieces of that range owned by other cards arrive per layer from host staging (Shared::segments).
- Per layer on a card: sweep (x += previous MLP output; RMSNorm; rotate; INT8; bf16 copy) | gates (bf16 small GEMM) + QKV | V maxima (sync 1: max across cards) | q / k / v prep | border keys and values (sync 2) | attention for video queries (list of key tiles per query tile) | text queries: one partial result per part, merged on the host in a fixed order (sync 3) | gate + rotate + INT8 + output projection | sweep (x += attention output; ...) | MLP in row chunks of 16,384: up/gate GEMM with SwiGLU epilogue -> Hadamard-4 + INT8 -> down GEMM.
- Rule that keeps 1, 2 and 4 cards bit-identical: anything summed over all keys (text queries) is accumulated per PART, and the parts are merged in a fixed order; parts are a function of the clip's geometry (and of Refiner::weights), never of the number of cards. Window lists are in ascending canonical order. The acceptance test for any change to the split is refiner_test same ... 0 0,1,2,3.
- Activation scales: per row for QKV and up/gate inputs (4x4 wave tile GEMM, M tile 128 = Cfg<4,4,2,4>), per (row, 256 columns) for the output projection and down (2x4 wave tile). down_proj's weights are tiled in natural column order with K padded 10920 -> 11008; the other linears use the transposed-group order rotq8 writes.
- Text rows are replicated on every card (identical values); text input is uploaded once per job per sequence (cond, uncond); the two guidance forwards run one after the other, each on all cards (exchanges are 3 % of a forward, so interleaving them would gain nothing here).
- Memory: 6.13 GB of weights + about 9.5 GB of work buffers per card at 1080p. In the server the refiner object exists only during a job's refine stage (build 8 s), so the decoder has the memory afterwards.
- Reuse for other models: the position split, tile lists and border exchange are generic for any model with local (windowed) attention; the kernels in refiner_k.hpp are width-4096 specific only through constants.
## Video decoder as built (2026-11-29; C069)
Files: ref/include/mref/turbo_vae.hpp (CPU reference, fp32 and bf16 modes), hip/vdec/vdec_k.hpp (kernels), hip/rt/vdec.hpp (decoder), server/magi2d.hip (stage 6), server/vae_worker.py (op "mux").
- Tensors are channel-last bf16 [F][H][W][C], plain (no tiling): 64 channels of a voxel are two full cache lines, so a 64-channel block of a row segment is read without waste.
- Convolution = GEMM without an im2col buffer. Workgroup: BM output positions along x of one (frame, row) x BN output channels (configs by output width: 512/256 -> BM 128, BN 256; 128 -> 256 x 128; 64 -> 256 x 64; conv_out -> 256 x 16). K loop over (dt, dy, 64-channel block): the BM + 2 input voxels of the row segment go to LDS once; the three dx taps are the same LDS tile read at row offsets 0, 1, 2 against their own [BN][64] weight tile. Weights: [Cout/BN][unit][BN][64], unit = ((dt * ky + dy) * ncb + cb) * kx + dx. Time padding = clamping the frame index, space padding = zeros in the loader.
- The same kernel does the 3x3 convolution after an upsampler (loader reads (y >> 1, x >> 1): no upsampled tensor exists), the time doubling (epilogue writes the two channel halves to frames 2f and 2f + 1, minus one when the chunk drops its first frame), and the residual add (epilogue; in place over the residual, which is how a block needs only three tensors).
- Rounding points mirror the fork's bf16 run: weights bf16, conv + bias rounded once, norm rounded, activation rounded, residual sum rounded. mref/turbo_vae.hpp in bf16 mode is the definition; fp32 mode is the checkpoint's arithmetic.
- Memory discipline: tensors are allocated and freed per stage with a device synchronisation before each free; peak = 3 tensors of the widest level (14.4 GB at 1080p). A block with a channel change computes its shortcut first so that the input can be dropped before conv1.
- Split: by chunk only (the decoder's own temporal chunks are independent). Cards with fewer chunks idle at the end; the spare chunks go to the last cards.
- In the server the decoder is resident (0.21 GB per card); frames go to the side-process as a raw RGB file in /dev/shm.
- Reuse: the convolution kernel is generic for any channel-last bf16 3-D / 2-D convolution with 1 or 3 taps per axis; an fp32-accurate variant (weights as two bf16 parts, as smalln_gemm does) is what the Wan 2.2 image encoder would need.
## Audio decoder as built (2026-11-29; C070)
Files: ref/include/mref/audio_vae.hpp, mref/resample.hpp, server/magi2d.hip (stage 6), server/vae_worker.py (op "mux" with "pcm").
- fp32 on the CPU by decision: the reference decodes in fp32 and audio is the priority; the stage is 6e11 multiply-adds, i.e. about 2 s on this CPU, and it runs while the cards decode the video.
- Tensors are time-major [T][C] with 28 zero rows before and after (the widest convolution reach is 27), so "same" padding is free and a tap is a row offset. A convolution works in blocks of 96 rows: the k shifted row windows are copied side by side into a cache-sized buffer and go through one GEMM against the packed [Cout][k * Cin] weights; bias and the residual are added in the same pass. One GEMM per tap over the whole sequence (the first version) was three times slower: it passes the output seven times.
- Transposed convolution (kernel 2s, stride s, padding s/2): output phase r of input position t is x[t] . W_r + x[t-1] . W_{r+s}; one [x[t] | x[t-1]] buffer per block serves all s phases.
- Snake needs 9.4e8 sines per clip: AVX2, four at a time through double precision (two-part pi/2 reduction, Cephes polynomials), 0.43 s on 24 threads.
- Weight normalisation is computed at load from weight_g / weight_v (per index of dimension 0: the input channel for the transposed convolutions).
- Time stretch = Fourier resampling with a plain mixed-radix DFT (smallest prime factor first, O(N * sum of factors)) in double; lengths are L * 2048 in and L * 1764 out.
- In the server the decoder object is resident (0.5 s to load, about 0.6 GB of RAM); a job's audio thread starts with the video decode and its PCM goes to the muxer as raw float32 in /dev/shm.
## MP4 writer and encoders as built (2026-11-29; C071)
Files: server/mp4.hpp, server/encode.hpp, server/mux_cli.cpp, scripts/build_codecs.sh.
- Split of responsibilities: the two encoders are libraries (x264 through its own API, FFmpeg's AAC encoder through libavcodec; both static, built with nothing else); everything around them is ours: colour conversion, sample bookkeeping, the MP4 container.
- Colour: RGB -> BT.709 limited-range 4:2:0 in 15-bit fixed point; chroma filtered [1 2 1]/4 on even columns and averaged over two rows (H.264's default siting). Tagged twice: in the stream (x264 VUI) and in the container (colr/nclx). Frames are converted in batches of 24 in parallel, then handed to x264 in order.
- x264: preset medium, CRF, High profile, headers out of band (avcC), 4-byte NAL lengths; its pts / dts (in frames) go straight into the sample table: dts is the decode index, ctts = (pts - dts) * ticks, the edit list starts at the first frame's composition time.
- Time base: 12800 ticks per second for both rates (512 ticks per frame at 25 fps, 1024 at 12.5 fps). A frame rate is expressed by the sample durations; setting a time base on a stream that was created at another rate does not change it (the earlier 540p bug).
- AAC: planar float in, 1024-sample frames, the last one short; the encoder's 1024 priming samples are removed by the audio track's edit list and the track's presented duration is the PCM length.
- File layout: ftyp, moov (built twice: once to learn its size, then with the final chunk offsets), mdat with one-second chunks alternating video and audio. Written to a .part file and renamed.
- Verification tool: scripts/mp4_check.py re-reads a file with FFmpeg's demuxer and decoders and compares frames (own inverse matrix) and audio with the sources.

## Reference images (C072)
- One frame through a video encoder: follow the first-chunk code path of the reference before porting anything. Here it removed two thirds of the convolution weights (causal padding: only the last temporal slice acts), both temporal convolutions, and half of two shortcut paths (they average with a zero frame).
- fp32 on the CPU, not on the cards: the reference is fp32, the cards' fast paths are bf16 / INT8, and one image is under a second. Maps are channel-last with a zero border so a 3x3 window is three memcpy runs; up to 96 output positions per GEMM, fewer on small maps so every thread has work; scratch buffers live per thread across convolutions (a fresh 2 MB vector per thread per convolution is mapped and unmapped by the allocator every time).
- "Same as Pillow" is a testable contract when the arithmetic is integer: the resize (22-bit fixed point), the JPEG decoder (libjpeg-turbo's integer IDCT, upsampling and colour tables) and PNG are compared byte for byte; test vectors come from the oracle image, including files the library cannot write itself (a small JPEG and PNG writer in the oracle script).
- Decoders read uploads, so they are treated as an attack surface: every table index and length is checked, sizes are bounded, inflate has an output limit, and tools/imgfuzz runs mutated files under AddressSanitizer and UBSan (it found one real overflow on its first run).
- An upload is decoded once when it arrives: the dispatcher gets the reason at upload time instead of a failed job.
- Comparing two encoders through finished samples does not work for this model (trajectory divergence, C032): compare what the engine receives (MAGI2D_DUMP_REFS), and include a control with none of our code in the difference.

## Threads, memory and the run-time image (C073)
- The parallel loops stay `#pragma omp`; what changed is who serves them. The compiler turns a region into a function plus calls to a run-time library; our code makes it emit 15 different calls (nm -u on the binary lists them). engine/rt/threads.cpp implements those on a pool of our own and is linked instead of the library. Advantages over rewriting every loop against a pool API: no change in 94 places, and the same object files can be linked either way, so "ours against the library" is an exact comparison.
- Team = the calling thread + the workers idle at that moment, reserved atomically. That makes barriers safe (every member is running) and lets regions from several threads share the pool. A region inside a region runs on its caller.
- Waiting is the whole performance question of such a run-time. Workers spin, then sleep on a futex. If they sleep too early the pool goes into a bad steady state: a region waits for a sleeper to wake, the others idle past their spin limit while waiting, and so every region pays for wake-ups. Measured: below about 2 ms regions cost 1.5-2x; from 5 ms on the timings equal libomp's (which spins 200 ms). How the spinning is done (pauses, yields) did not matter.
- Statistics switch (MAGI2_THREADS_STATS=1): regions, team sizes, and the caller's time split into waking workers, its own share and waiting for the others. It showed that the audio decoder spent 0.8 s of 2.1 s in parallel regions: the rest was the allocator mapping and unmapping 130-260 MB buffers.
- Large work buffers are recycled (mref/bufpool.hpp): blocks of 1 MB and more go back to a free list and are handed out again. Contents are not cleared; every user of these buffers already wrote before reading (they came uninitialised from the allocator).
- Scratch that a loop body needs per thread lives in `static thread_local` storage, not in a vector created inside the region.
- Run-time image: list what the live process maps (/proc/<pid>/maps), copy exactly those files into an empty image. The loader finds them through LD_LIBRARY_PATH; /etc/group is needed only because the container is started with a group name.