#!/bin/bash
# Build CPU tools of engine/ref with the build image's clang, each twice: linked against our thread run-time
# (engine/rt/threads.cpp, no OpenMP library) and against libomp. For head-to-head timing and for checking results.
# usage: scripts/build_clang_tools.sh <tool> [<tool> ...]     -> engine/ref/build/clang/<tool>_ours, <tool>_libomp
set -e
exec docker run --rm -v /root/magi2:/root/magi2 -w /root/magi2/engine/ref ${BUILD_IMAGE:-$(docker image inspect magi2-build >/dev/null 2>&1 && echo magi2-build || echo magi2-dev72)} bash -c "set -e; mkdir -p build/clang; CXX=/opt/rocm/lib/llvm/bin/clang++
  \$CXX -std=c++17 -O3 -march=native -c ../rt/threads.cpp -o build/clang/threads.o
  for t in $*; do \$CXX -std=c++17 -O3 -march=native -fopenmp -Iinclude -c tools/\$t.cpp -o build/clang/\$t.o 2>&1 | grep -E 'error' || true
    \$CXX build/clang/\$t.o build/clang/threads.o -o build/clang/\${t}_ours -lpthread; \$CXX build/clang/\$t.o -o build/clang/\${t}_libomp -fopenmp; echo built \$t; done"
