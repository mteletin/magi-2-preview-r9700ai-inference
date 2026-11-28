// Expert banks arrive from the checkpoint in natural layout ([E][1280][256] gate and up, [E][256][1280] down). The fused expert
// kernel wants them tiled, gate/up interleaved in 16-row tiles and with K transposed inside each 256-group (moe_i8_k.hpp).
// Doing that on the host needs a second 110 GB copy in RAM or on disk; instead the raw bytes are uploaded and rearranged on the
// device. One thread per 16 destination bytes: 16 byte loads at stride 16 from one source row, one 16-byte store.
#pragma once
#include "gemm_i8_k.hpp"
namespace rp {
// G, U: [E][1280][256] -> wgu [E][10][4][256][64]
__global__ void repack_gu(const int8_t* G, const int8_t* U, int8_t* wgu, int E) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x, per_e = 10L * 4 * 256 * 4, e = idx / per_e; if (e >= E) return; const int c = (int)(idx % per_e);
  const int c16 = c % 4, row = (c / 4) % 256, kb = (c / 1024) % 4, blk = c / 4096, r = blk * 256 + row, n = (r / 32) * 16 + r % 16, b = kb * 4 + c16;   // dst k' = 16 b + a  <-  src k = 16 a + b
  const int8_t* src = ((r % 32) >= 16 ? U : G) + (e * 1280 + n) * 256 + b; unsigned w[4] = {0, 0, 0, 0};
  for (int a = 0; a < 16; ++a) w[a / 4] |= (unsigned)(uint8_t)src[16 * a] << (8 * (a % 4));
  *(v4i*)(wgu + idx * 16) = v4i{(int)w[0], (int)w[1], (int)w[2], (int)w[3]};
}
// D: [E][256][1280] -> wd [E][20][256][64]
__global__ void repack_dn(const int8_t* D, int8_t* wd, int E) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x, per_e = 20L * 256 * 4, e = idx / per_e; if (e >= E) return; const int c = (int)(idx % per_e);
  const int c16 = c % 4, n = (c / 4) % 256, kb = c / 1024, kk0 = kb * 64 + c16 * 16, g = kk0 / 256, b = (kk0 % 256) / 16;
  const int8_t* src = D + (e * 256 + n) * 1280 + g * 256 + b; unsigned w[4] = {0, 0, 0, 0};
  for (int a = 0; a < 16; ++a) w[a / 4] |= (unsigned)(uint8_t)src[16 * a] << (8 * (a % 4));
  *(v4i*)(wd + idx * 16) = v4i{(int)w[0], (int)w[1], (int)w[2], (int)w[3]};
}
}  // namespace rp
