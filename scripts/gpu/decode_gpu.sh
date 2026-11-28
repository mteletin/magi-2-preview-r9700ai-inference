#!/bin/bash
# Decode MAGI-2 latents (audio -> WAV, video -> MP4 with audio) with the fork's VAE code on one GPU (torch-ROCm in the oracle image).
# usage: decode_gpu.sh <name under /root/magi2/runs without .safetensors> [gpu index=3] [--no-video]
NAME=$1; GPU=${2:-3}; shift; shift
SA=$(ls /root/huggingface_cache/hub/models--Comfy-Org--stable-audio-open-1.0/snapshots/*/stable-audio-open-1.0.safetensors); TV=$(ls /root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/vae/magi2_turbo_vae.safetensors)
exec docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined --ipc=host -e HIP_VISIBLE_DEVICES=$GPU \
  -v /root/magi2/src/fork-master:/src/fork:ro -v /root/huggingface_cache:/root/huggingface_cache:ro -v /root/magi2/oracle:/out -v /root/magi2/runs:/runs -m 100g magi2-oracle \
  /opt/venv/bin/python3 /out/oracle_decode.py /runs/$NAME.safetensors /runs/$NAME $SA $TV --gpu "$@"
