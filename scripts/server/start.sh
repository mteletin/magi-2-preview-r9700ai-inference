#!/bin/bash
# Start the MAGI-2 job server (engine/server/magi2d) as container "magi2d" on port 8192 (override: PORT=...).
# It needs all four GPUs to itself: stop the other GPU profile first (ComfyUI workers / DeepSeek).
# No automatic restart by default (RESTART=on-failure to change): after a reboot the GPU profile switcher decides who gets the cards.
# Image: magi2-dev72 (ROCm 7.2, no Python needed: every stage of a job runs inside magi2d). The earlier PyTorch / Pillow / PyAV
# paths (--ref-encoder torch, --video-decoder torch, --audio-decoder torch, --muxer pyav) need IMAGE=magi2-oracle.
# usage: start.sh [extra magi2d options]      logs: docker logs -f magi2d      stop: scripts/server/stop.sh
set -e
PORT=${PORT:-8192}; IMAGE=${IMAGE:-magi2-dev72}; M=/root/magi2; HF=/root/huggingface_cache/hub
MG=$(ls -d $HF/models--appmana--MAGI-2-preview-int8/snapshots/*)
TE=$(ls $HF/models--appmana--Qwen3.5-27B-int8/snapshots/*/text_encoders/qwen3.5_27b_int8_convrot.safetensors)
SA=$(ls $HF/models--Comfy-Org--stable-audio-open-1.0/snapshots/*/stable-audio-open-1.0.safetensors)
RF=$MG/diffusion_models/magi2_refiner_int8_convrot.safetensors; RFOPT=(); [ -f $RF ] && RFOPT=(--refiner $RF)   # the 1080p refiner (optional)
TOKEN=/root/comfy/custom_nodes/.mobvision_token; TOKMOUNT=(); [ -f $TOKEN ] && TOKMOUNT=(-v $TOKEN:$TOKEN:ro)
ENVS=(); for v in MAGI2_VAE_CPU MAGI2D_DUMP_REFS; do [ -n "${!v}" ] && ENVS+=(-e "$v=${!v}"); done   # test switches: side-process on the CPU, dump of the reference rows
docker rm -f magi2d >/dev/null 2>&1 || true
exec docker run -d --name magi2d --restart ${RESTART:-no} --ulimit core=0 --device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined --ipc=host --shm-size 16g "${ENVS[@]}" \
  -p $PORT:$PORT -v $M:$M -v /root/huggingface_cache:/root/huggingface_cache:ro -v $M/src/fork-master:/src/fork:ro "${TOKMOUNT[@]}" -w $M $IMAGE \
  $M/engine/server/magi2d --port $PORT --ckpt $MG/diffusion_models --te $TE --wan-vae $MG/vae/magi2_wan2.2_vae_fp32.safetensors --turbo-vae $MG/vae/magi2_turbo_vae.safetensors --audio-vae $SA "${RFOPT[@]}" "$@"
