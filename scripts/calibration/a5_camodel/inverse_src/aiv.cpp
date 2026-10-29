#include <stdint.h>
#include "c_api/asc_simd.h"
__aicore__ inline void body(__gm__ uint8_t *pool, uint64_t region,
                            uint32_t op, uint32_t bytes, uint32_t repeats) {
  __gm__ uint8_t *base = pool + (uint64_t)block_idx * region;
  __ubuf__ uint8_t *ub = (__ubuf__ uint8_t *)get_imm(0);
  if (op == 4) {
    copy_gm_to_ubuf_align_v2(ub, base + region - bytes, 0, 1, bytes, 0, 0, false, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
  }
  // dav_3510 SyncAll<true>: mode 0, flag 14. Complete ALL cores'
  // preloads before any core issues the measured copy. No GM polling traffic.
  pipe_barrier(PIPE_ALL);
  ffts_cross_core_sync(PIPE_MTE3, (uint16_t)(1 | (14 << 8)));
  wait_flag_dev(PIPE_S, 14);
  for (uint32_t i = 0; i < repeats; ++i) {
    __gm__ uint8_t *address = base + (uint64_t)i * bytes;
    if (op == 3) copy_gm_to_ubuf_align_v2(ub, address, 0, 1, bytes, 0, 0, false, 0, 0, 0);
    else copy_ubuf_to_gm_align_v2(address, ub, 0, 1, bytes, 0, 0, 0);
  }
  pipe_barrier(PIPE_ALL);
}
#define BW_CASE(ID, OP, BYTES, REPEATS) \
extern "C" __global__ __aicore__ void bw_case_##ID(__gm__ uint8_t *pool, uint64_t region) { \
  body(pool, region, OP, BYTES, REPEATS); \
}
#include "aiv_cases.inc"
#undef BW_CASE
extern "C" int call_kernel(uint32_t id, uint32_t cores, void *stream, uint8_t *pool, uint64_t region) {
  switch (id) {
#define BW_CASE(ID, OP, BYTES, REPEATS) case ID: bw_case_##ID<<<cores, nullptr, stream>>>(pool, region); return 0;
#include "aiv_cases.inc"
#undef BW_CASE
  default: return 1;
  }
}
