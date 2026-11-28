#!/bin/bash
# Build magi2d inside the GPU image (hipcc for gfx1201; OpenMP for the CPU text encoder; -march=native: this box only).
# usage: engine/server/build.sh        (run on the host; it enters the magi2-dev72 image itself)
set -e
exec /root/magi2/scripts/gpu/run_gpu.sh bash -c "ulimit -c 0; cd /root/magi2/engine/server && hipcc --offload-arch=gfx1201 -O3 -std=c++17 -pthread -fopenmp -march=native -I/root/magi2/engine/ref/include magi2d.hip -o magi2d && ls -la magi2d"
