#!/bin/bash
# Build engine/rt/threads_test twice inside the build image (clang from ROCm's LLVM): against our run-time (engine/rt/threads.cpp,
# no OpenMP library linked) and against libomp, for comparison. usage: scripts/build_threads_test.sh [extra compiler flags for ours]
set -e
exec docker run --rm -v /root/magi2:/root/magi2 -w /root/magi2/engine/rt ${BUILD_IMAGE:-$(docker image inspect magi2-build >/dev/null 2>&1 && echo magi2-build || echo magi2-dev72)} bash -c "set -e; mkdir -p build; CXX=/opt/rocm/lib/llvm/bin/clang++
  \$CXX -std=c++17 -O2 -march=native -fopenmp -c threads_test.cpp -o build/threads_test.o
  \$CXX -std=c++17 -O3 -march=native $* -c threads.cpp -o build/threads.o
  \$CXX build/threads_test.o build/threads.o -o build/threads_test_ours -lpthread $*
  \$CXX build/threads_test.o -o build/threads_test_libomp -fopenmp
  echo 'undefined OpenMP symbols of the test object:'; nm -u build/threads_test.o | grep -c 'kmpc\|omp_'; ldd build/threads_test_ours | grep -c omp || true"
