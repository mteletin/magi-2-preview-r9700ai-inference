#!/bin/bash
# Encode reference images for MAGI-2 with the fork's Wan 2.2 encoder (fp32) in the oracle image, on CPU (default) or one GPU.
# usage: ref_encode.sh <out name under /root/magi2/runs, without .safetensors> <width> <height> <image under /root/magi2/runs> [...] [--gpu N]
NAME=$1; W=$2; H=$3; shift 3; DEV=(); IMGS=(); GPUFLAG=
while [ $# -gt 0 ]; do if [ "$1" = "--gpu" ]; then DEV=(--device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=$2); GPUFLAG=--gpu; shift 2; else IMGS+=("/runs/$1"); shift; fi; done
VAE=$(ls /root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/vae/magi2_wan2.2_vae_fp32.safetensors)
exec docker run --rm "${DEV[@]}" --ipc=host -v /root/magi2/src/fork-master:/src/fork:ro -v /root/huggingface_cache:/root/huggingface_cache:ro -v /root/magi2/oracle:/out -v /root/magi2/runs:/runs -m 100g magi2-oracle \
  /opt/venv/bin/python3 /out/oracle_ref_encode.py $VAE /runs/$NAME.safetensors $W $H "${IMGS[@]}" $GPUFLAG
