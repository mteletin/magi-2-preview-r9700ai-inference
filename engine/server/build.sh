#!/bin/bash
# Build magi2d inside the GPU image (hipcc for gfx1201; OpenMP for the CPU text encoder; -march=native: this box only).
# The H.264 and AAC encoders are static libraries built once by scripts/build_codecs.sh (third_party/codecs).
# usage: engine/server/build.sh        (run on the host; it enters the magi2-dev72 image itself)
set -e
exec /root/magi2/scripts/gpu/run_gpu.sh bash -c "ulimit -c 0; cd /root/magi2/engine/server && hipcc --offload-arch=gfx1201 -O3 -std=c++17 -pthread -fopenmp -march=native -I/root/magi2/engine/ref/include -I/root/magi2/third_party/codecs/include magi2d.hip -o magi2d -L/root/magi2/third_party/codecs/lib -lx264 -lavcodec -lavutil -lm -ldl && ls -la magi2d"
