#include <hip/hip_runtime.h>
#include <cstdio>
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));
__global__ void k(const float* x, int* packed, float* back, float* d) {
  int l = threadIdx.x; int w = __builtin_amdgcn_cvt_pk_fp8_f32(x[2 * l], x[2 * l + 1], 0, false);  // low word
  w = __builtin_amdgcn_cvt_pk_fp8_f32(x[2 * l] * 0.5f, x[2 * l + 1] * 0.5f, w, true);                // high word
  packed[l] = w; back[2 * l] = __builtin_amdgcn_cvt_f32_fp8(w, 0); back[2 * l + 1] = __builtin_amdgcn_cvt_f32_fp8(w, 1);
  v2i a = {w, w}, b = {w, w}; v8f c = {}; c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c); d[l] = c[0];
  v8i ci = {}; ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, ci, false); d[32 + l] = (float)ci[0]; }
int main() { float hx[64]; for (int i = 0; i < 64; ++i) hx[i] = (i - 32) * 0.37f; float *dx, *db, *dd; int* dp; hipMalloc(&dx, 256); hipMalloc(&db, 256); hipMalloc(&dd, 256); hipMalloc(&dp, 128);
  hipMemcpy(dx, hx, 256, hipMemcpyHostToDevice); k<<<1, 32>>>(dx, dp, db, dd); float hb[64]; hipMemcpy(hb, db, 256, hipMemcpyDeviceToHost);
  printf("fp8 e4m3 roundtrip: "); for (int i = 30; i < 40; ++i) printf("%.3f->%.3f ", hx[i], hb[i]); printf("\n"); return 0; }
