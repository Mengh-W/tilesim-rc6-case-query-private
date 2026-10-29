// Ascend C Mmad API-level benchmark for dav-c220 / 910B3.

#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void KernelBody(uint64_t reps) {
  constexpr uint16_t m = 16;
  constexpr uint16_t n = 16;
  constexpr uint16_t k = 16;

  TPipe pipe;
  TBuf<TPosition::A2> l0a_buf;
  TBuf<TPosition::B2> l0b_buf;
  TBuf<TPosition::CO1> l0c_buf;
  pipe.InitBuffer(l0a_buf, 4096);
  pipe.InitBuffer(l0b_buf, 4096);
  pipe.InitBuffer(l0c_buf, 4096);

  LocalTensor<half> l0a = l0a_buf.AllocTensor<half>();
  LocalTensor<half> l0b = l0b_buf.AllocTensor<half>();
  LocalTensor<float> l0c = l0c_buf.AllocTensor<float>();
  MmadParams params(m, n, k, static_cast<uint8_t>(0), false, true);

  for (uint64_t r = 0; r < reps; r++) {
    Mmad(l0c, l0a, l0b, params);
  }
}

extern "C" __global__ __aicore__ void k_mmad_api(__gm__ uint8_t* pool,
                                                 uint64_t reps) {
  (void)pool;
  KernelBody(reps);
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps) {
  k_mmad_api<<<blockDim, nullptr, stream>>>(pool, reps);
}
