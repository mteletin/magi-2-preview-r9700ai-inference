#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned v8u __attribute__((ext_vector_type(8)));
typedef unsigned short v8us __attribute__((ext_vector_type(8)));
__global__ void cvt_std(const float* a, __bf16* o) { const v8f v = *(const v8f*)(a + threadIdx.x * 8); v8bf r; for (int e = 0; e < 8; ++e) r[e] = (__bf16)v[e]; *(v8bf*)(o + threadIdx.x * 8) = r; }
// round-to-nearest-even on the bit pattern (finite inputs; no NaN quieting)
__global__ void cvt_fast(const float* a, __bf16* o) { const v8f v = *(const v8f*)(a + threadIdx.x * 8); v8u u = (v8u)v; u += 0x7FFFu + ((u >> 16) & 1u); const v8us h = __builtin_convertvector(u >> 16, v8us); *(v8us*)(o + threadIdx.x * 8) = h; }
__global__ void ext_std(const __bf16* a, float* o) { const v8bf v = *(const v8bf*)(a + threadIdx.x * 8); v8f r; for (int e = 0; e < 8; ++e) r[e] = (float)v[e]; *(v8f*)(o + threadIdx.x * 8) = r; }
int main() { return 0; }
