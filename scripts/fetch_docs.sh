#!/bin/bash
# Cache online documentation used in this project. Raw bytes only, never executed.
# usage: fetch_docs.sh   (writes docs-cache/<name> and appends to docs-cache/MANIFEST.tsv)
cd /root/magi2/docs-cache || exit 1
fetch(){ name="$1"; url="$2"
  [ -s "$name" ] && { echo "have $name"; return; }
  code=$(curl -sSL -m 120 -A "Mozilla/5.0 (docs-cache)" -o "$name.part" -w "%{http_code}" "$url")
  if [ "$code" = 200 ] && [ -s "$name.part" ]; then mv "$name.part" "$name"
    printf "%s\t%s\t%s\t%s\t%s\n" "$(date -Is)" "$name" "$(sha256sum "$name"|cut -c1-64)" "$(stat -c%s "$name")" "$url" >> MANIFEST.tsv; echo "ok   $name"
  else rm -f "$name.part"; echo "FAIL $name ($code) $url"; fi; }
R=https://rocm.docs.amd.com/en
fetch rocm-10.2.0-release-notes.md      $R/docs-10.2.0/_sources/about/release-notes.md
fetch rocm-10.0.0-release-notes.md      $R/docs-10.0.0/_sources/about/release-notes.md
fetch rocm-10.1.0-release-notes.html    $R/docs-10.1.0/about/release-notes.html
fetch rocm-10.0.0-transition-guide.md   $R/docs-10.0.0/_sources/about/transition-guide-TheRock.md
fetch rocm-10.2.0-transition-guide.md   $R/docs-10.2.0/_sources/about/transition-guide-TheRock.md
fetch rocm-10.0.0-compat-matrix.html    $R/docs-10.0.0/compatibility/compatibility-matrix.html
fetch rocm-10.0.0-core-components.html  $R/docs-10.0.0/components/core.html
fetch rocm-10.0.0-changelog.md          $R/docs-10.0.0/_sources/release/changelog.md
fetch rocm-pytorch-compat-latest.html   $R/latest/compatibility/ml-compatibility/pytorch-compatibility.html
fetch gpuopen-wmma-rdna4-part1.html     https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-1/
fetch gpuopen-wmma-rdna4-part2.html     https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/
fetch amd-r9700-product-page.html       https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html
fetch wccftech-r9700.html               https://wccftech.com/amd-radeon-ai-pro-r9700-gpu-4x-more-tops-2x-ai-performance-vs-radeon-pro-w7800/
fetch vllm-forum-rdna4-fp8-wmma.md      https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900.md
fetch rocm-te-issue-359.json            https://api.github.com/repos/ROCm/TransformerEngine/issues/359
fetch rocm-libraries-issue-7192.json    https://api.github.com/repos/ROCm/rocm-libraries/issues/7192
fetch llamacpp-pr-17156.json            https://api.github.com/repos/ggml-org/llama.cpp/pulls/17156
fetch llamacpp-disc-21043.html          https://github.com/ggml-org/llama.cpp/discussions/21043
fetch llamacpp-disc-15021.html          https://github.com/ggml-org/llama.cpp/discussions/15021
fetch kimi-k25-w4a8-blog.html           https://rocm.blogs.amd.com/artificial-intelligence/kimi-k2.5-w4a8/README.html
fetch arxiv-2601.16536.html             https://arxiv.org/html/2601.16536v1
fetch vllm-mixed-precision-kernels.html https://docs.vllm.ai/en/latest/api/vllm/model_executor/kernels/linear/mixed_precision/
fetch hf-appmana-magi2-int8-README.md   https://huggingface.co/appmana/MAGI-2-preview-int8/raw/14bd09837669a3921cb4c7d530ab5c20085d4097/README.md
fetch hf-appmana-magi2-int8-api.json    "https://huggingface.co/api/models/appmana/MAGI-2-preview-int8?blobs=true"
fetch hf-appmana-qwen35-27b-int8-api.json "https://huggingface.co/api/models/appmana/Qwen3.5-27B-int8?blobs=true"
fetch hf-sandai-magi2-preview-README.md https://huggingface.co/sand-ai/MAGI-2-preview/raw/main/README.md
fetch hf-sandai-magi2-preview-api.json  "https://huggingface.co/api/models/sand-ai/MAGI-2-preview?blobs=true"
fetch github-sandai-magi2-README.md     https://raw.githubusercontent.com/SandAI-org/MAGI-2-preview/main/README.md
fetch vllm-omni-magi2-recipe.md         https://raw.githubusercontent.com/vllm-project/vllm-omni/main/recipes/SandAI/MAGI-2-preview-L20X.md
fetch huangguo-magi2-multigpu.html      https://huangguo.design/blog/magi-2-multi-gpu-deployment/en
fetch phoronix-rocm-10.html             https://phoronix.com/news/AMD-ROCm-10.0
fetch rocm-blog-rocm10.html             https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-x-blog/README.html
fetch kyuz0-r9700-comfy-README.md       https://raw.githubusercontent.com/kyuz0/amd-r9700-comfy/main/README.md
# error-correction literature (2026-11-28)
fetch arxiv-2305.10657-PTQD.pdf          https://arxiv.org/pdf/2305.10657
fetch arxiv-2403.19140-QNCD.html         https://arxiv.org/html/2403.19140v2
fetch arxiv-2406.02540-ViDiT-Q.html      https://arxiv.org/html/2406.02540v3
fetch arxiv-2310.03270-EfficientDM.html  https://arxiv.org/html/2310.03270v4
fetch arxiv-2505.03804-MoEQuant.pdf      https://arxiv.org/pdf/2505.03804
fetch arxiv-2506.13329-EAQuant.html      https://arxiv.org/html/2506.13329v3
fetch arxiv-2410.21271-EoRA.html         https://arxiv.org/html/2410.21271v5
fetch arxiv-2608.14149-QuaSAR.pdf        https://arxiv.org/pdf/2608.14149
fetch arxiv-2604.18117-LoRaQ.pdf         https://arxiv.org/pdf/2604.18117
fetch arxiv-2210.17323-GPTQ.pdf          https://arxiv.org/pdf/2210.17323
fetch arxiv-2102.05426-BRECQ.pdf         https://arxiv.org/pdf/2102.05426
fetch arxiv-2302.04304-Q-Diffusion.pdf   https://arxiv.org/pdf/2302.04304
# reference-image path (C072): the exact arithmetic of Pillow's resize and of libjpeg-turbo's decoder
PIL=https://raw.githubusercontent.com/python-pillow/Pillow/12.2.0/src
for f in libImaging/Resample.c libImaging/Convert.c libImaging/Unpack.c libImaging/Paste.c libImaging/JpegDecode.c PIL/Image.py PIL/ImageOps.py PIL/JpegImagePlugin.py PIL/PngImagePlugin.py; do fetch pillow-12.2.0-$(basename $f) $PIL/$f; done
LJT=https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/3.1.4.1/src
for f in jidctint.c jdsample.c jdcolor.c jdcolext.c jdhuff.c jdphuff.c jdmarker.c jdcoefct.c jdmaster.c jdapimin.c jdinput.c jutils.c jdmainct.c; do fetch libjpeg-turbo-3.1.4.1-$f $LJT/$f; done
# thread run-time (C073): the interface the compiler emits for `#pragma omp`, from the LLVM that hipcc is
OMPSRC=https://raw.githubusercontent.com/ROCm/llvm-project/rocm-7.2.4/openmp/runtime/src
for f in kmp_csupport.cpp kmp_sched.cpp kmp_dispatch.cpp kmp_runtime.cpp kmp.h; do fetch llvm-openmp-roc724-$f $OMPSRC/$f; done
