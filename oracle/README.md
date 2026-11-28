# Golden oracle (CPU): the fork's own MAGI-2 code
Purpose: authoritative reference outputs (authors' semantics) to validate our C++ engine layer by layer, and to text-encode prompts. NOT for bulk data generation (too slow).
- Image `magi2-oracle` = magi2-dev72 (comfyui-rocm:h3 + cmake; torch 2.9.1+rocm7.2.4) + comfy-kitchen 0.2.42 py3-none-any (sha256 20f4668e..., verified vs fork lock) + packages from oracle-deps.txt at the versions pinned in the fork's ci/locks/pylock.linux-py312.toml. Dockerfile: oracle/docker/Dockerfile.
- Fork source mounted read-only: /root/magi2/src/fork-master (b7e50fb) -> /src/fork. Weights mounted read-only from /root/huggingface_cache. No GPU devices passed (--cpu).
- oracle_forward.py: seeded tiny input (video [1,48,2,4,4], audio [1,64,8], context [1,16,5120]*0.5, sigma 0.6), forward hooks on all 40 layers -> out/tiny_forward.safetensors (86 tensors).
- Observed: load 2.3 s (lazy), forward 456 s for 56 tokens: the CPU path dequantises every expert bank (emulated int8_tensorwise -> fp32), so cost is ~weight-bound, not token-bound.
Run: docker run --rm -v /root/magi2/src/fork-master:/src/fork:ro -v /root/huggingface_cache:/root/huggingface_cache:ro -v /root/magi2/oracle:/out -m 220g magi2-oracle /opt/venv/bin/python3 /out/oracle_forward.py <index.json> /out/out/<name>.safetensors
