// Ascend C API-level benchmark kernel for additional dav-c220 / 910B3 APIs.
//
// The measured hot loops call AscendC APIs directly. Setup work such as
// DataCopy and Compare mask preparation for Select stays outside the loop.

#include "kernel_operator.h"

using namespace AscendC;

enum ApiId : int64_t {
  API_LN = 101,
  API_LEAKY_RELU = 102,
  API_CAST_F16_F32 = 103,
  API_CAST_F32_F16 = 104,
  API_CAST_F32_F32_FLOOR = 105,
  API_COMPARE = 106,
  API_COMPARE_SCALAR = 107,
  API_SELECT = 108,
  API_BRCB = 109,
  API_BLOCK_REDUCE_SUM = 110,
  API_BLOCK_REDUCE_MAX = 111,
  API_BLOCK_REDUCE_MIN = 112,
  API_WHOLE_REDUCE_SUM = 113,
  API_WHOLE_REDUCE_MAX = 114,
  API_WHOLE_REDUCE_MIN = 115,
  API_REDUCE_SUM = 116,
  API_REDUCE_MAX = 117,
  API_REDUCE_MIN = 118,
};

template <typename T>
__aicore__ inline void RunGenericApi(int64_t api_id,
                                     const LocalTensor<T>& dst,
                                     const LocalTensor<T>& src0,
                                     const LocalTensor<T>& src1,
                                     const LocalTensor<uint8_t>& mask,
                                     const LocalTensor<T>& tmp,
                                     int32_t count,
                                     int32_t repeat_time) {
  if (api_id == API_LN) {
    Ln(dst, src0, count);
  } else if (api_id == API_LEAKY_RELU) {
    LeakyRelu(dst, src0, T(0.125), count);
  } else if (api_id == API_COMPARE) {
    Compare(mask, src0, src1, CMPMODE::GT, count);
  } else if (api_id == API_COMPARE_SCALAR) {
    CompareScalar(mask, src0, T(0), CMPMODE::EQ, count);
  } else if (api_id == API_SELECT) {
    Select(dst, mask, src0, src1, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
  } else if (api_id == API_BLOCK_REDUCE_SUM) {
    BlockReduceSum(dst, src0, repeat_time, 256 / sizeof(T), 1, 1, 8);
  } else if (api_id == API_BLOCK_REDUCE_MAX) {
    BlockReduceMax(dst, src0, repeat_time, 256 / sizeof(T), 1, 1, 8);
  } else if (api_id == API_BLOCK_REDUCE_MIN) {
    BlockReduceMin(dst, src0, repeat_time, 256 / sizeof(T), 1, 1, 8);
  } else if (api_id == API_WHOLE_REDUCE_SUM) {
    WholeReduceSum(dst, src0, 256 / sizeof(T), repeat_time, 1, 1, 8);
  } else if (api_id == API_WHOLE_REDUCE_MAX) {
    WholeReduceMax(dst, src0, 256 / sizeof(T), repeat_time, 1, 1, 8);
  } else if (api_id == API_WHOLE_REDUCE_MIN) {
    WholeReduceMin(dst, src0, 256 / sizeof(T), repeat_time, 1, 1, 8);
  } else if (api_id == API_REDUCE_SUM) {
    ReduceSum(dst, src0, tmp, count);
  } else if (api_id == API_REDUCE_MAX) {
    ReduceMax(dst, src0, tmp, count, false);
  } else if (api_id == API_REDUCE_MIN) {
    ReduceMin(dst, src0, tmp, count, false);
  }
}

template <typename T>
__aicore__ inline void KernelGeneric(__gm__ uint8_t* pool, uint64_t reps,
                                     int64_t api_id, int32_t count,
                                     int32_t repeat_time) {
  const uint32_t bytes = (uint32_t)(count * sizeof(T));
  const uint64_t bid = block_idx;
  __gm__ uint8_t* base = pool + bid * (uint64_t)bytes * 5u;

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrc0;
  TBuf<TPosition::VECCALC> ubSrc1;
  TBuf<TPosition::VECCALC> ubMask;
  TBuf<TPosition::VECCALC> ubTmp;
  pipe.InitBuffer(ubDst, bytes);
  pipe.InitBuffer(ubSrc0, bytes);
  pipe.InitBuffer(ubSrc1, bytes);
  pipe.InitBuffer(ubMask, (uint32_t)count);
  pipe.InitBuffer(ubTmp, bytes);

  LocalTensor<T> dst = ubDst.AllocTensor<T>();
  LocalTensor<T> src0 = ubSrc0.AllocTensor<T>();
  LocalTensor<T> src1 = ubSrc1.AllocTensor<T>();
  LocalTensor<uint8_t> mask = ubMask.AllocTensor<uint8_t>();
  LocalTensor<T> tmp = ubTmp.AllocTensor<T>();

  GlobalTensor<T> gm0;
  GlobalTensor<T> gm1;
  GlobalTensor<T> gmOut;
  gm0.SetGlobalBuffer((__gm__ T*)base, count);
  gm1.SetGlobalBuffer((__gm__ T*)(base + bytes), count);
  gmOut.SetGlobalBuffer((__gm__ T*)(base + bytes * 2u), count);

  DataCopy(src0, gm0, count);
  DataCopy(src1, gm1, count);
  if (api_id == API_SELECT) {
    Compare(mask, src0, src1, CMPMODE::GT, count);
  }
  PipeBarrier<PIPE_V>();

  for (uint64_t r = 0; r < reps; r++) {
    RunGenericApi<T>(api_id, dst, src0, src1, mask, tmp, count, repeat_time);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, count);
}

__aicore__ inline void KernelCast(__gm__ uint8_t* pool, uint64_t reps,
                                  int64_t api_id, int32_t count) {
  const uint32_t hbytes = (uint32_t)(count * sizeof(half));
  const uint32_t fbytes = (uint32_t)(count * sizeof(float));
  const uint32_t stride = fbytes * 3u;
  __gm__ uint8_t* base = pool + block_idx * (uint64_t)stride;

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubHalf;
  TBuf<TPosition::VECCALC> ubHalfOut;
  TBuf<TPosition::VECCALC> ubFloat;
  TBuf<TPosition::VECCALC> ubFloatOut;
  pipe.InitBuffer(ubHalf, hbytes);
  pipe.InitBuffer(ubHalfOut, hbytes);
  pipe.InitBuffer(ubFloat, fbytes);
  pipe.InitBuffer(ubFloatOut, fbytes);

  LocalTensor<half> halfSrc = ubHalf.AllocTensor<half>();
  LocalTensor<half> halfDst = ubHalfOut.AllocTensor<half>();
  LocalTensor<float> floatSrc = ubFloat.AllocTensor<float>();
  LocalTensor<float> floatDst = ubFloatOut.AllocTensor<float>();

  GlobalTensor<half> gmHalf;
  GlobalTensor<float> gmFloat;
  GlobalTensor<float> gmFloatOut;
  gmHalf.SetGlobalBuffer((__gm__ half*)base, count);
  gmFloat.SetGlobalBuffer((__gm__ float*)(base + fbytes), count);
  gmFloatOut.SetGlobalBuffer((__gm__ float*)(base + fbytes * 2u), count);

  DataCopy(halfSrc, gmHalf, count);
  DataCopy(floatSrc, gmFloat, count);
  PipeBarrier<PIPE_V>();

  for (uint64_t r = 0; r < reps; r++) {
    if (api_id == API_CAST_F16_F32) {
      Cast(floatDst, halfSrc, RoundMode::CAST_NONE, count);
    } else if (api_id == API_CAST_F32_F16) {
      Cast(halfDst, floatSrc, RoundMode::CAST_NONE, count);
    } else if (api_id == API_CAST_F32_F32_FLOOR) {
      Cast(floatDst, floatSrc, RoundMode::CAST_FLOOR, count);
    }
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmFloatOut, floatDst, count);
}

template <typename T>
__aicore__ inline void KernelBrcb(__gm__ uint8_t* pool, uint64_t reps,
                                  int32_t repeat_time) {
  const uint32_t src_elems = (uint32_t)(repeat_time * 8);
  const uint32_t dst_elems = (uint32_t)(repeat_time * 8 * 32 / sizeof(T));
  const uint32_t bytes = dst_elems * sizeof(T);
  __gm__ uint8_t* base = pool + block_idx * (uint64_t)bytes * 2u;

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrc;
  pipe.InitBuffer(ubDst, bytes);
  pipe.InitBuffer(ubSrc, src_elems * sizeof(T));

  LocalTensor<T> dst = ubDst.AllocTensor<T>();
  LocalTensor<T> src = ubSrc.AllocTensor<T>();
  GlobalTensor<T> gm0;
  GlobalTensor<T> gmOut;
  gm0.SetGlobalBuffer((__gm__ T*)base, src_elems);
  gmOut.SetGlobalBuffer((__gm__ T*)(base + bytes), dst_elems);

  DataCopy(src, gm0, src_elems);
  PipeBarrier<PIPE_V>();

  BrcbRepeatParams params;
  params.dstBlkStride = 1;
  params.dstRepStride = 8;
  for (uint64_t r = 0; r < reps; r++) {
    Brcb(dst, src, (uint8_t)repeat_time, params);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, dst_elems);
}

extern "C" __global__ __aicore__ void k_extended_vec_api(
    __gm__ uint8_t* pool, uint64_t reps, int64_t api_id, int64_t count,
    int64_t dtype_code, int64_t repeat_time) {
  if (api_id == API_CAST_F16_F32 || api_id == API_CAST_F32_F16 ||
      api_id == API_CAST_F32_F32_FLOOR) {
    KernelCast(pool, reps, api_id, (int32_t)count);
  } else if (api_id == API_BRCB) {
    if (dtype_code == 32) {
      KernelBrcb<float>(pool, reps, (int32_t)repeat_time);
    } else {
      KernelBrcb<half>(pool, reps, (int32_t)repeat_time);
    }
  } else if (dtype_code == 32) {
    KernelGeneric<float>(pool, reps, api_id, (int32_t)count, (int32_t)repeat_time);
  } else {
    KernelGeneric<half>(pool, reps, api_id, (int32_t)count, (int32_t)repeat_time);
  }
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps, int64_t api_id, int64_t count,
                            int64_t dtype_code, int64_t repeat_time) {
  k_extended_vec_api<<<blockDim, nullptr, stream>>>(
      pool, reps, api_id, count, dtype_code, repeat_time);
}
