// Compile-only smoke test: do the gfx12 integer WMMA builtins compile and lower on this toolchain?
#include <hip/hip_runtime.h>
typedef int   v8i __attribute__((ext_vector_type(8)));
typedef int   v2i __attribute__((ext_vector_type(2)));
typedef int   v4i __attribute__((ext_vector_type(4)));
extern "C" __global__ void k_iu8(const v2i* a, const v2i* b, v8i* c) {
  int t = threadIdx.x; v8i acc = c[t];
  acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[t], true, b[t], acc, false);
  c[t] = acc; }
extern "C" __global__ void k_iu4(const v2i* a, const v2i* b, v8i* c) {
  int t = threadIdx.x; v8i acc = c[t];
  acc = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a[t], true, b[t], acc, false);
  c[t] = acc; }
