#!/bin/bash
# Build magi2d inside the build image (hipcc for gfx1201; -march=native: the binary is for this machine's CPU).
# - `#pragma omp` is compiled as usual (-fopenmp) but the binary is linked against our own thread run-time (engine/rt/threads.cpp)
#   instead of libomp: compile and link are separate steps so that the compiler driver does not add the OpenMP library.
# - The C++ runtime (libstdc++, libgcc) is linked statically.
# - The H.264 and AAC encoders are static libraries built once by scripts/build_codecs.sh (third_party/codecs).
# What stays dynamic: the C library (libc, libm) and the ROCm runtime (libamdhip64 and what it loads).
# No GPU is needed to compile. Build image: magi2-build (engine/docker/Dockerfile.build) when present, else magi2-dev72;
# BUILD_IMAGE=... overrides. MAGI2D_OUT=<name> writes another file name (to build beside a running server).
# usage: engine/server/build.sh [libomp]     (run on the host; it enters the build image itself)
#        "libomp": link the OpenMP library instead of our run-time (for comparisons) -> magi2d_libomp
set -e
IMG=${BUILD_IMAGE:-$(docker image inspect magi2-build >/dev/null 2>&1 && echo magi2-build || echo magi2-dev72)}
if [ "$1" = libomp ]; then RT="-fopenmp"; OUT=${MAGI2D_OUT:-magi2d_libomp}; else RT="threads.o"; OUT=${MAGI2D_OUT:-magi2d}; fi
exec docker run --rm -v /root/magi2:/root/magi2 -w /root/magi2/engine/server $IMG bash -c "set -e; ulimit -c 0
  hipcc --offload-arch=gfx1201 -O3 -std=c++17 -pthread -fopenmp -march=native -I/root/magi2/engine/ref/include -I/root/magi2/third_party/codecs/include -c magi2d.hip -o magi2d.o
  /opt/rocm/lib/llvm/bin/clang++ -O3 -std=c++17 -march=native -c ../rt/threads.cpp -o threads.o
  hipcc --offload-arch=gfx1201 -pthread magi2d.o $RT -o $OUT.new -static-libstdc++ -static-libgcc -L/root/magi2/third_party/codecs/lib -lx264 -lavcodec -lavutil -lm -ldl
  mv -f $OUT.new $OUT; rm -f magi2d.o; ls -la $OUT; echo 'built in image: $IMG'; echo 'shared libraries:'; ldd $OUT | awk '{print \$1}' | tr '\n' ' '; echo; echo -n 'undefined OpenMP symbols left: '; nm -u $OUT | grep -c 'kmpc\|omp_\|GOMP' || true"
