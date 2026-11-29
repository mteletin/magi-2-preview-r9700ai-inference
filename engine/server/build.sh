#!/bin/bash
# Build magi2d inside the GPU image (hipcc for gfx1201; -march=native: this box only).
# - `#pragma omp` is compiled as usual (-fopenmp) but the binary is linked against our own thread run-time (engine/rt/threads.cpp)
#   instead of libomp: compile and link are separate steps so that the compiler driver does not add the OpenMP library.
# - The C++ runtime (libstdc++, libgcc) is linked statically.
# - The H.264 and AAC encoders are static libraries built once by scripts/build_codecs.sh (third_party/codecs).
# What stays dynamic: the C library (libc, libm) and the ROCm runtime (libamdhip64 and what it loads).
# usage: engine/server/build.sh [libomp]     (run on the host; it enters the magi2-dev72 image itself)
#        "libomp": link the OpenMP library instead of our run-time (for comparisons) -> magi2d_libomp
set -e
if [ "$1" = libomp ]; then RT="-fopenmp"; OUT=magi2d_libomp; else RT="threads.o"; OUT=magi2d; fi
exec /root/magi2/scripts/gpu/run_gpu.sh bash -c "set -e; ulimit -c 0; cd /root/magi2/engine/server
  hipcc --offload-arch=gfx1201 -O3 -std=c++17 -pthread -fopenmp -march=native -I/root/magi2/engine/ref/include -I/root/magi2/third_party/codecs/include -c magi2d.hip -o magi2d.o
  /opt/rocm/lib/llvm/bin/clang++ -O3 -std=c++17 -march=native -c ../rt/threads.cpp -o threads.o
  hipcc --offload-arch=gfx1201 -pthread magi2d.o $RT -o $OUT -static-libstdc++ -static-libgcc -L/root/magi2/third_party/codecs/lib -lx264 -lavcodec -lavutil -lm -ldl
  rm -f magi2d.o; ls -la $OUT; echo 'shared libraries:'; ldd $OUT | awk '{print \$1}' | tr '\n' ' '; echo; echo -n 'undefined OpenMP symbols left: '; nm -u $OUT | grep -c 'kmpc\|omp_\|GOMP' || true"
