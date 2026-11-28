#!/bin/bash
# Run a command in the magi2-dev72 image with all 4 GPUs. usage: run_gpu.sh <cmd...>
exec docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined --ipc=host --shm-size 16g \
  -v /root/magi2:/root/magi2 -v /root/huggingface_cache:/root/huggingface_cache:ro -w /root/magi2 magi2-dev72 "$@"
