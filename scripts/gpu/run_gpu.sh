#!/bin/bash
# Run a command in the build image (magi2-build when present, else magi2-dev72; BUILD_IMAGE overrides) with all 4 GPUs. usage: run_gpu.sh <cmd...>
exec docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --security-opt seccomp=unconfined --ipc=host --shm-size 16g \
  -v /root/magi2:/root/magi2 -v /root/huggingface_cache:/root/huggingface_cache:ro -w /root/magi2 ${BUILD_IMAGE:-$(docker image inspect magi2-build >/dev/null 2>&1 && echo magi2-build || echo magi2-dev72)} "$@"
