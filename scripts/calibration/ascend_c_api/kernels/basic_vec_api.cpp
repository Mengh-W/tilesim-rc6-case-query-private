// Ascend C API-level benchmark kernel for dav-c220 / 910B3.
//
// The hot loop calls AscendC APIs (Add, Exp, Adds, ...), not bare CCE
// intrinsics.  GM copies are outside the hot loop and are amortized by reps.

#include "kernel_operator.h"

using namespace AscendC;

enum ApiId : int64_t {
  API_ADD = 1,
  API_SUB = 2,
  API_MUL = 3,
  API_DIV = 4,
  API_MAX = 5,
  API_MIN = 6,
  API_ABS = 7,
  API_EXP = 8,
  API_SQRT = 9,
  API_ADDS = 10,
  API_MULS = 11,
  API_DUPLICATE = 12,
};

template <typename T>
__aicore__ inline void RunOneApi(int64_t api_id, const LocalTensor<T>& dst,
                                 const LocalTensor<T>& src0,
                                 const LocalTensor<T>& src1, int32_t count) {
  if (api_id == API_ADD) {
    Add(dst, src0, src1, count);
  } else if (api_id == API_SUB) {
    Sub(dst, src0, src1, count);
  } else if (api_id == API_MUL) {
    Mul(dst, src0, src1, count);
  } else if (api_id == API_DIV) {
    Div(dst, src0, src1, count);
  } else if (api_id == API_MAX) {
    Max(dst, src0, src1, count);
  } else if (api_id == API_MIN) {
    Min(dst, src0, src1, count);
  } else if (api_id == API_ABS) {
    Abs(dst, src0, count);
  } else if (api_id == API_EXP) {
    Exp(dst, src0, count);
  } else if (api_id == API_SQRT) {
    Sqrt(dst, src0, count);
  } else if (api_id == API_ADDS) {
    Adds(dst, src0, T(1.25), count);
  } else if (api_id == API_MULS) {
    Muls(dst, src0, T(1.25), count);
  } else if (api_id == API_DUPLICATE) {
    Duplicate(dst, T(1.25), count);
  }
}

template <typename T>
__aicore__ inline void KernelBody(__gm__ uint8_t* pool, uint64_t reps,
                                  int64_t api_id, int32_t count) {
  const uint32_t bytes = (uint32_t)(count * sizeof(T));
  const uint64_t bid = block_idx;
  __gm__ uint8_t* base = pool + bid * (uint64_t)bytes * 3u;

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrc0;
  TBuf<TPosition::VECCALC> ubSrc1;
  pipe.InitBuffer(ubDst, bytes);
  pipe.InitBuffer(ubSrc0, bytes);
  pipe.InitBuffer(ubSrc1, bytes);

  LocalTensor<T> dst = ubDst.AllocTensor<T>();
  LocalTensor<T> src0 = ubSrc0.AllocTensor<T>();
  LocalTensor<T> src1 = ubSrc1.AllocTensor<T>();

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
    RunOneApi<T>(api_id, dst, src0, src1, count);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, count);
}

extern "C" __global__ __aicore__ void k_basic_vec_api(
    __gm__ uint8_t* pool, uint64_t reps, int64_t api_id, int64_t count,
    int64_t dtype_code, uint32_t) {
  if (dtype_code == 32) {
    KernelBody<float>(pool, reps, api_id, (int32_t)count);
  } else {
    KernelBody<half>(pool, reps, api_id, (int32_t)count);
  }
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps, int64_t api_id, int64_t count,
                            int64_t dtype_code, uint32_t unused) {
  k_basic_vec_api<<<blockDim, nullptr, stream>>>(pool, reps, api_id, count,
                                                dtype_code, unused);
}
