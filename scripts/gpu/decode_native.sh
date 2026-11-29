#!/bin/bash
# Decode MAGI-2 latents with OUR decoders: video on the GPUs (engine/hip/rt/vdec_test), audio on the CPU
# (engine/ref/build/adec_validate), then write the MP4 (H.264 + AAC through PyAV / FFmpeg in the oracle image; no PyTorch).
# usage: decode_native.sh <name under /root/magi2/runs without .safetensors> [gpus=0,1,2,3] [--fps25]     (--fps25 for a refined clip)
set -e
NAME=$1; GPUS=${2:-0,1,2,3}; shift; [ $# -gt 0 ] && shift; M=/root/magi2
SA=$(ls /root/huggingface_cache/hub/models--Comfy-Org--stable-audio-open-1.0/snapshots/*/stable-audio-open-1.0.safetensors); TV=$(ls /root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/vae/magi2_turbo_vae.safetensors)
RGB=/dev/shm/magi2_$$.rgb; PCM=/dev/shm/magi2_$$.f32; trap 'rm -f $RGB $PCM' EXIT
OMP_NUM_THREADS=12 $M/engine/ref/build/adec_validate decode $SA $M/runs/$NAME.safetensors $PCM | tail -1 &
OUT=$(docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined --ipc=host -v $M:$M -v /root/huggingface_cache:/root/huggingface_cache:ro magi2-dev72 \
  bash -c "ulimit -c 0; $M/engine/hip/rt/vdec_test decode $TV $M/runs/$NAME.safetensors $RGB $GPUS 1" | grep "decode 0"); echo "video: $OUT"; wait
WH=$(echo "$OUT" | sed -E 's/.* frames ([0-9]+)x([0-9]+) .*/\1 \2/')
docker run --rm --ipc=host -v $M:$M magi2-oracle /opt/venv/bin/python3 $M/oracle/mux_rgb.py $RGB $WH $PCM $M/runs/$NAME "$@" 2>&1 | grep -E "^audio:|^video:|^mp4|Error|error"
