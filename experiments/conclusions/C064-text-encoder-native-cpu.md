---
id: C064
title: Text encoder on the box in our own C++ (tokenizer + Qwen3.5-27B forward, CPU fp32): ids identical to the fork on 8,089 strings, embeddings at cosine >= 0.99998 on 26 prompts, 2-4 s per prompt on 12 cores; SandAI's tokenizer isolates ASCII '0'..'U' (an unsupported \U escape in their pattern) and we reproduce it
kind: conclusion
basis: experiment (CPU, real checkpoint, fork as oracle) + established-fact (SandAI and fork source read; cached under docs-cache/sandai-src)
status: settled for the CPU path; GPU offload of the matrix products is designed, not built
date: 2026-11-28
depends_on: C001 C015 C035
---

Raw: results/tok_test.txt, results/prompt_test.txt, results/te_cpu_check.txt, logs/te_dump.log, runs/te_dump/barista_fig.safetensors (oracle per-layer dump).
Code: engine/ref/include/mref/{json,unicode_tables,qwen_tok,magi2_prompt,qwen35}.hpp, engine/ref/tools/{tok_test,prompt_test,te_encode}.cpp, engine/assets/qwen35_tokenizer/ (vocab.json, merges.txt, tokenizer_config.json copied from the fork), scripts/gen/gen_unicode_tables.py, oracle/{tok_dump,tok_vectors,prompt_vectors,oracle_te_dump}.py.

## What the text encoder is (established fact: fork comfy/text_encoders/{magi2,qwen35,llama}.py, SandAI inference/model/qwen35.py)
- Qwen3.5-27B used as a plain encoder: raw prompt, no chat template, no BOS/EOS, cut at 7000 tokens, empty prompt = one <|endoftext|>. Output = residual stream after layer 62 of 64 (hidden_states[-3]), no final norm, 5120 wide.
- 64 layers, hidden 5120, MLP 17408 (SwiGLU). 48 layers are Gated DeltaNet ("linear attention": 16 key heads x 128, 48 value heads x 128, causal depthwise conv k=4, l2-normalised q/k, per-head 128x128 recurrent state with learned decay, gated RMSNorm output); every 4th layer is causal softmax attention (24 query heads, 4 key/value heads, head 256, q_proj also carries a per-channel sigmoid output gate, RoPE theta 1e7 on the first 64 dims, split-half).
- Checkpoint appmana/Qwen3.5-27B-int8: same INT8 ConvRot format as MAGI-2 (Hadamard-256 groups, per-row fp32 scales), including the embedding table; in_proj_a/b, conv and norms are bf16/fp32. 25.7 GB of language-model weights; 62 layers used = ~23.4e9 weights touched per token.
- A structured prompt (JSON object with "global_layer", SandAI's enhancer schema) is flattened to compact text first; any other string passes unchanged.

## Tokenizer finding (established fact + experiment)
SandAI's "isolate every CJK character" pattern is a raw string ending in `\U00020000-\U0002FFFF`. The regex engine behind `tokenizers` (Oniguruma) has no `\U` escape, so that tail means the characters U, 0, 2, F and the range '0'..'U'. Effect: every ASCII character from '0' to 'U' (digits, `: ; < = > ? @`, capitals A-U) becomes its own pre-token, and the plane-2 CJK range is NOT isolated. Example: " She" is tokenised as " ", "S", "he" instead of the single token " She". The fork copies the pattern, so its output has the same property; the model was presumably trained on text tokenised this way (its own inference code does it), so we reproduce it rather than "fix" it. Our first implementation without the quirk mismatched 4,334 of 8,089 test strings; with it, 0.

## Results
- Tokenizer (NFC from generated Unicode 15.0 tables, added-token matching, CJK/'0'..'U' isolation, Qwen regex with ordered alternation, byte-level BPE): 8,089 strings (24 calibration prompts, negative prompt, 60 hand-made multilingual/whitespace/emoji/special-token cases, 8,000 fuzz strings) -> 245,086 tokens, 0 id mismatches against the fork; 14 "<Figure k>" index cases, 0 mismatches. Load 0.27 s, encoding negligible.
- Prompt flattening + reference hint (port of SandAI's json_to_compact_markdown and _ensure_figure_tokens): 417 cases built from SandAI's sample enhanced prompt with random deletions/replacements, 0 mismatches for both functions (the fork itself raises on 5 further malformed cases; ours treats those fields as empty).
- Forward: per-layer comparison on a 41-token prompt: residual stream rel error 1.0e-3 to 2.6e-3 at every layer, final cosine 0.999997. The residual is the oracle's, not ours: the fork on CPU dequantises weights to bf16 before computing in fp32; rounding our exact embedding to bf16 reproduces the oracle's to 5e-6. Our path uses the stored INT8 values exactly (activations rotated, fp32).
- 26 reference prompts (calib/text): token counts identical, cosine 0.99998 to 0.999998 (rel 0.19-0.70%).
- CPU time (Threadripper PRO 3945WX, 12 cores, AVX2): 2.1-4.0 s for 36-69 tokens, 24.8 s for the 429-token negative prompt; ~755 GFLOP/s in the matrix products (INT8 weights converted to fp32 inside the GEMM packing, read straight from the mapped checkpoint; no weight copy in RAM, no VRAM).

## Not done / limits
- GPU offload of the matrix products is not built. Design (reasoning): keep everything else on the host in fp32 and send only the big products to a card, as W8A16 = two INT8 digit planes through the existing INT8 WMMA kernel (exact integer arithmetic, error ~2^-15 of the row maximum). Expected ~1-2 s for any prompt length instead of 2-70 s; it would need ~6.5 GB per card resident or a re-upload per encode. Worth it mainly for long structured prompts.
- Tables are Unicode 15.0 (Python 3.12); code points assigned later are treated as unassigned.
- A list or object placed where the schema expects text is printed JSON-style, not as Python repr (never seen in practice).
