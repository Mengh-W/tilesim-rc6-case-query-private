#include <stdint.h>
#include "c_api/asc_simd.h"

__aicore__ inline void body(__gm__ uint8_t *pool, uint64_t region,
                            uint32_t op, uint32_t bytes, uint32_t repeats) {
  __gm__ uint8_t *base = pool + (uint64_t)block_idx * region;
  __cbuf__ half *l1 = (__cbuf__ half *)get_imm(0);
  __ca__ half *a = (__ca__ half *)get_imm(0);
  __cb__ half *b = (__cb__ half *)get_imm(0);
  __cc__ float *c = (__cc__ float *)get_imm(0);
  if (op == 1 || op == 2) {
    asc_copy_gm2l1((__cbuf__ void *)l1, (__gm__ void *)base, (uint16_t)1,
                   (uint16_t)(bytes / 32), 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  }
  if (op == 5) {
    // Produce a valid FP32 M x 16 accumulator from initialized FP16 inputs.
    const uint16_t m = bytes / 64;
    const uint32_t a_bytes = m * 16 * 2;
    asc_copy_gm2l1((__cbuf__ void *)l1, (__gm__ void *)base, (uint16_t)1,
                   (uint16_t)((a_bytes + 512) / 32), 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_copy_l12l0a(a, l1, 0, 0, 1, (uint8_t)(a_bytes / 512), 1, 0);
    asc_copy_l12l0b(b, l1 + a_bytes / 2, 0, 0, 1, 1, 1, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    asc_mmad(c, a, b, m, 16, 16, 0, false, false, true);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  }
  // dav_3510 AIC-to-AIC barrier: mode 0, flag 11. Pure cube launch;
  // do not use mixed-kernel SyncAll, which also waits for attached AIVs.
  pipe_barrier(PIPE_ALL);
  ffts_cross_core_sync(PIPE_FIX, (uint16_t)(1 | (11 << 8)));
  wait_flag_dev(PIPE_S, 11);
  for (uint32_t i = 0; i < repeats; ++i) {
    if (op == 0) {
      asc_copy_gm2l1((__cbuf__ void *)l1, (__gm__ void *)(base + (uint64_t)i * bytes),
                     (uint16_t)1, (uint16_t)(bytes / 32), 0, 0, 0);
    } else if (op == 1) {
      asc_copy_l12l0a(a, l1, 0, 0, 1, (uint8_t)(bytes / 512), 1, 0);
    } else if (op == 2) {
      asc_copy_l12l0b(b, l1, 0, 0, 1, (uint8_t)(bytes / 512), 1, 0);
    } else if (op == 5) {
      const uint16_t m = bytes / 64;
      asc_copy_l0c2ub((__ubuf__ float *)get_imm(0), c, 16, m, m, m,
                      1, false, 0, 0, 0, 0, false, false, 0, 0, false,
                      0, false, false, false, false);
    }
  }
  pipe_barrier(PIPE_ALL);
}

#define BW_CASE(ID, OP, BYTES, REPEATS) \
extern "C" __global__ __aicore__ void bw_case_##ID(__gm__ uint8_t *pool, uint64_t region) { \
  body(pool, region, OP, BYTES, REPEATS); \
}
#include "aic_cases.inc"
#undef BW_CASE
extern "C" int call_kernel(uint32_t id, uint32_t cores, void *stream, uint8_t *pool, uint64_t region) {
  switch (id) {
#define BW_CASE(ID, OP, BYTES, REPEATS) case ID: bw_case_##ID<<<cores, nullptr, stream>>>(pool, region); return 0;
#include "aic_cases.inc"
#undef BW_CASE
  default: return 1;
  }
}
