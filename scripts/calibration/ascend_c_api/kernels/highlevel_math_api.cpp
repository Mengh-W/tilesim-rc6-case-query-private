// Ascend C high-level math API benchmark kernel for dav-c220 / 910B3.

#include "kernel_operator.h"
#include "lib/activation/sigmoid.h"
#include "lib/activation/swish.h"
#include "lib/math/log.h"
#include "lib/math/power.h"
#include "lib/math/tanh.h"

using namespace AscendC;

enum ApiId : int64_t {
  API_LOG = 201,
  API_SIGMOID = 202,
  API_SWISH = 203,
  API_TANH = 204,
  API_POWER_SCALAR = 205,
  API_POWER_TENSOR = 206,
};

template <typename T>
__aicore__ inline void RunMathApi(int64_t api_id, const LocalTensor<T>& dst,
                                  const LocalTensor<T>& src0,
                                  const LocalTensor<T>& src1,
                                  const LocalTensor<uint8_t>& tmp,
                                  int32_t count) {
  if (api_id == API_LOG) {
    Log(dst, src0, (uint32_t)count);
  } else if (api_id == API_SIGMOID) {
    Sigmoid(dst, src0, tmp, (uint32_t)count);
  } else if (api_id == API_SWISH) {
    Swish(dst, src0, (uint32_t)count, T(1.0));
  } else if (api_id == API_TANH) {
    Tanh(dst, src0, tmp, (uint32_t)count);
  } else if (api_id == API_POWER_SCALAR) {
    Power(dst, src0, T(1.5), tmp, (uint32_t)count);
  } else if (api_id == API_POWER_TENSOR) {
    Power(dst, src0, src1, tmp, (uint32_t)count);
  }
}

template <typename T>
__aicore__ inline void KernelBody(__gm__ uint8_t* pool, uint64_t reps,
                                  int64_t api_id, int32_t count) {
  const uint32_t bytes = (uint32_t)(count * sizeof(T));
  const uint32_t tmp_bytes = bytes * 8u;
  const uint64_t bid = block_idx;
  __gm__ uint8_t* base = pool + bid * (uint64_t)(bytes * 3u);

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrc0;
  TBuf<TPosition::VECCALC> ubSrc1;
  TBuf<TPosition::VECCALC> ubTmp;
  pipe.InitBuffer(ubDst, bytes);
  pipe.InitBuffer(ubSrc0, bytes);
  pipe.InitBuffer(ubSrc1, bytes);
  pipe.InitBuffer(ubTmp, tmp_bytes);

  LocalTensor<T> dst = ubDst.AllocTensor<T>();
  LocalTensor<T> src0 = ubSrc0.AllocTensor<T>();
  LocalTensor<T> src1 = ubSrc1.AllocTensor<T>();
  LocalTensor<uint8_t> tmp = ubTmp.AllocTensor<uint8_t>();

  GlobalTensor<T> gm0;
  GlobalTensor<T> gm1;
  GlobalTensor<T> gmOut;
  gm0.SetGlobalBuffer((__gm__ T*)base, count);
  gm1.SetGlobalBuffer((__gm__ T*)(base + bytes), count);
  gmOut.SetGlobalBuffer((__gm__ T*)(base + bytes * 2u), count);

  DataCopy(src0, gm0, count);
  DataCopy(src1, gm1, count);
  PipeBarrier<PIPE_V>();

  for (uint64_t r = 0; r < reps; r++) {
    RunMathApi<T>(api_id, dst, src0, src1, tmp, count);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, count);
}

extern "C" __global__ __aicore__ void k_highlevel_math_api(
    __gm__ uint8_t* pool, uint64_t reps, int64_t api_id, int64_t count,
    int64_t dtype_code) {
  if (dtype_code == 32) {
    KernelBody<float>(pool, reps, api_id, (int32_t)count);
  } else {
    KernelBody<half>(pool, reps, api_id, (int32_t)count);
  }
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps, int64_t api_id, int64_t count,
                            int64_t dtype_code) {
  k_highlevel_math_api<<<blockDim, nullptr, stream>>>(pool, reps, api_id, count,
                                                     dtype_code);
}
