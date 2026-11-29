#!/bin/bash
# Decode MAGI-2 latents with OUR video decoder on the GPUs (engine/hip/rt/vdec_test), then write the MP4 with the audio
# (audio decoder and muxer are still the fork's code / PyAV in the oracle image).
# usage: decode_native.sh <name under /root/magi2/runs without .safetensors> [gpus=0,1,2,3] [--fps25]     (--fps25 for a refined clip)
set -e
NAME=$1; GPUS=${2:-0,1,2,3}; shift; [ $# -gt 0 ] && shift; M=/root/magi2
SA=$(ls /root/huggingface_cache/hub/models--Comfy-Org--stable-audio-open-1.0/snapshots/*/stable-audio-open-1.0.safetensors); TV=$(ls /root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/vae/magi2_turbo_vae.safetensors)
RGB=/dev/shm/magi2_$$.rgb; trap 'rm -f $RGB' EXIT
OUT=$(docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined --ipc=host -v $M:$M -v /root/huggingface_cache:/root/huggingface_cache:ro magi2-dev72 \
  bash -c "ulimit -c 0; $M/engine/hip/rt/vdec_test decode $TV $M/runs/$NAME.safetensors $RGB $GPUS 1" | grep "decode 0"); echo "video: $OUT"
WH=$(echo "$OUT" | sed -E 's/.* frames ([0-9]+)x([0-9]+) .*/\1 \2/')
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined --ipc=host -e HIP_VISIBLE_DEVICES=${GPUS##*,} \
  -v $M/src/fork-master:/src/fork:ro -v /root/huggingface_cache:/root/huggingface_cache:ro -v $M:$M -m 100g magi2-oracle \
  /opt/venv/bin/python3 $M/oracle/mux_rgb.py $RGB $WH $M/runs/$NAME.safetensors $M/runs/$NAME $SA --gpu "$@" 2>&1 | grep -E "^audio:|^video:|^mp4|Error|error"
