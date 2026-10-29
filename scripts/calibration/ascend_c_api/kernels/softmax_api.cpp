// Ascend C SoftMax / SoftmaxFlashV2 API-level benchmark for dav-c220 / 910B3.

#include "kernel_operator.h"
#include "lib/activation/softmax.h"
#include "lib/activation/softmaxflashv2.h"

using namespace AscendC;

enum ApiId : int64_t {
  API_SOFTMAX = 501,
  API_SOFTMAX_FLASH_V2 = 502,
};

__aicore__ inline SoftMaxTiling MakeSoftMaxTiling(uint32_t m, uint32_t k,
                                                  uint32_t src_type_size,
                                                  uint32_t reduce_type_size,
                                                  uint32_t tmp_bytes) {
  SoftMaxTiling tiling;
  SoftMaxShapeInfo shape = {m, k, m, k};
  SoftMaxTilingFunc(tmp_bytes, shape, tiling, src_type_size, reduce_type_size,
                    true, false);
  return tiling;
}

template <typename T>
__aicore__ inline void RunSoftmaxApi(int64_t api_id, const LocalTensor<T>& dst,
                                     const LocalTensor<T>& sum,
                                     const LocalTensor<T>& max,
                                     const LocalTensor<T>& exp_max,
                                     const LocalTensor<T>& src,
                                     const LocalTensor<T>& in_sum,
                                     const LocalTensor<T>& in_max,
                                     const LocalTensor<uint8_t>& tmp,
                                     const SoftMaxTiling& tiling,
                                     const SoftMaxShapeInfo& shape) {
  if (api_id == API_SOFTMAX) {
    SoftMax<T, false, true, false>(dst, sum, max, src, tmp, tiling, shape);
  } else if (api_id == API_SOFTMAX_FLASH_V2) {
    SoftmaxFlashV2<T, false, false, true, false>(
        dst, sum, max, src, exp_max, in_sum, in_max, tmp, tiling, shape);
  }
}

__aicore__ inline void RunSoftmaxApiHalf(
    int64_t api_id, const LocalTensor<half>& dst, const LocalTensor<float>& sum,
    const LocalTensor<float>& max, const LocalTensor<half>& exp_max,
    const LocalTensor<half>& src, const LocalTensor<float>& in_sum,
    const LocalTensor<float>& in_max, const LocalTensor<uint8_t>& tmp,
    const SoftMaxTiling& tiling, const SoftMaxShapeInfo& shape) {
  if (api_id == API_SOFTMAX) {
    SoftMax<half, false, true, false>(dst, sum, max, src, tmp, tiling, shape);
  } else if (api_id == API_SOFTMAX_FLASH_V2) {
    SoftmaxFlashV2<half, false, false, true, false>(
        dst, sum, max, src, exp_max, in_sum, in_max, tmp, tiling, shape);
  }
}

template <typename T>
__aicore__ inline void KernelBodyFloat(__gm__ uint8_t* pool, uint64_t reps,
                                       int64_t api_id, uint32_t m,
                                       uint32_t k) {
  const uint32_t count = m * k;
  const uint32_t bytes = count * sizeof(T);
  const uint32_t row_bytes = m * 8u * sizeof(T);
  const uint32_t tmp_bytes = 64u * 1024u;
  const uint32_t stride = bytes * 3u + row_bytes * 5u + tmp_bytes;
  __gm__ uint8_t* base = pool + block_idx * static_cast<uint64_t>(stride);

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrc;
  TBuf<TPosition::VECCALC> ubSum;
  TBuf<TPosition::VECCALC> ubMax;
  TBuf<TPosition::VECCALC> ubExpMax;
  TBuf<TPosition::VECCALC> ubInSum;
  TBuf<TPosition::VECCALC> ubInMax;
  TBuf<TPosition::VECCALC> ubTmp;
  pipe.InitBuffer(ubDst, bytes);
  pipe.InitBuffer(ubSrc, bytes);
  pipe.InitBuffer(ubSum, row_bytes);
  pipe.InitBuffer(ubMax, row_bytes);
  pipe.InitBuffer(ubExpMax, row_bytes);
  pipe.InitBuffer(ubInSum, row_bytes);
  pipe.InitBuffer(ubInMax, row_bytes);
  pipe.InitBuffer(ubTmp, tmp_bytes);

  LocalTensor<T> dst = ubDst.AllocTensor<T>();
  LocalTensor<T> src = ubSrc.AllocTensor<T>();
  LocalTensor<T> sum = ubSum.AllocTensor<T>();
  LocalTensor<T> max = ubMax.AllocTensor<T>();
  LocalTensor<T> exp_max = ubExpMax.AllocTensor<T>();
  LocalTensor<T> in_sum = ubInSum.AllocTensor<T>();
  LocalTensor<T> in_max = ubInMax.AllocTensor<T>();
  LocalTensor<uint8_t> tmp = ubTmp.AllocTensor<uint8_t>();

  GlobalTensor<T> gmSrc;
  GlobalTensor<T> gmOut;
  gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base), count);
  gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + bytes), count);
  DataCopy(src, gmSrc, count);
  PipeBarrier<PIPE_V>();

  SoftMaxShapeInfo shape = {m, k, m, k};
  SoftMaxTiling tiling =
      api_id == API_SOFTMAX_FLASH_V2
          ? SoftMaxFlashV2TilingFunc(shape, sizeof(T), sizeof(T), tmp_bytes,
                                     false, true, false, false)
          : MakeSoftMaxTiling(m, k, sizeof(T), sizeof(T), tmp_bytes);

  for (uint64_t r = 0; r < reps; r++) {
    RunSoftmaxApi<T>(api_id, dst, sum, max, exp_max, src, in_sum, in_max, tmp,
                     tiling, shape);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, count);
}

__aicore__ inline void KernelBodyHalf(__gm__ uint8_t* pool, uint64_t reps,
                                      int64_t api_id, uint32_t m,
                                      uint32_t k) {
  const uint32_t count = m * k;
  const uint32_t bytes = count * sizeof(half);
  const uint32_t row_bytes_f = m * 8u * sizeof(float);
  const uint32_t row_bytes_h = m * 8u * sizeof(half);
  const uint32_t tmp_bytes = 64u * 1024u;
  const uint32_t stride = bytes * 3u + row_bytes_f * 4u + row_bytes_h + tmp_bytes;
  __gm__ uint8_t* base = pool + block_idx * static_cast<uint64_t>(stride);

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrc;
  TBuf<TPosition::VECCALC> ubSum;
  TBuf<TPosition::VECCALC> ubMax;
  TBuf<TPosition::VECCALC> ubExpMax;
  TBuf<TPosition::VECCALC> ubInSum;
  TBuf<TPosition::VECCALC> ubInMax;
  TBuf<TPosition::VECCALC> ubTmp;
  pipe.InitBuffer(ubDst, bytes);
  pipe.InitBuffer(ubSrc, bytes);
  pipe.InitBuffer(ubSum, row_bytes_f);
  pipe.InitBuffer(ubMax, row_bytes_f);
  pipe.InitBuffer(ubExpMax, row_bytes_h);
  pipe.InitBuffer(ubInSum, row_bytes_f);
  pipe.InitBuffer(ubInMax, row_bytes_f);
  pipe.InitBuffer(ubTmp, tmp_bytes);

  LocalTensor<half> dst = ubDst.AllocTensor<half>();
  LocalTensor<half> src = ubSrc.AllocTensor<half>();
  LocalTensor<float> sum = ubSum.AllocTensor<float>();
  LocalTensor<float> max = ubMax.AllocTensor<float>();
  LocalTensor<half> exp_max = ubExpMax.AllocTensor<half>();
  LocalTensor<float> in_sum = ubInSum.AllocTensor<float>();
  LocalTensor<float> in_max = ubInMax.AllocTensor<float>();
  LocalTensor<uint8_t> tmp = ubTmp.AllocTensor<uint8_t>();

  GlobalTensor<half> gmSrc;
  GlobalTensor<half> gmOut;
  gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base), count);
  gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base + bytes), count);
  DataCopy(src, gmSrc, count);
  PipeBarrier<PIPE_V>();

  SoftMaxShapeInfo shape = {m, k, m, k};
  SoftMaxTiling tiling =
      api_id == API_SOFTMAX_FLASH_V2
          ? SoftMaxFlashV2TilingFunc(shape, sizeof(half), sizeof(float),
                                     tmp_bytes, false, true, false, false)
          : MakeSoftMaxTiling(m, k, sizeof(half), sizeof(float), tmp_bytes);

  for (uint64_t r = 0; r < reps; r++) {
    RunSoftmaxApiHalf(api_id, dst, sum, max, exp_max, src, in_sum, in_max, tmp,
                      tiling, shape);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, count);
}

extern "C" __global__ __aicore__ void k_softmax_api(
    __gm__ uint8_t* pool, uint64_t reps, int64_t api_id, int64_t m, int64_t k,
    int64_t dtype_code) {
  if (dtype_code == 32) {
    KernelBodyFloat<float>(pool, reps, api_id, static_cast<uint32_t>(m),
                           static_cast<uint32_t>(k));
  } else {
    KernelBodyHalf(pool, reps, api_id, static_cast<uint32_t>(m),
                   static_cast<uint32_t>(k));
  }
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps, int64_t api_id, int64_t m,
                            int64_t k, int64_t dtype_code) {
  k_softmax_api<<<blockDim, nullptr, stream>>>(pool, reps, api_id, m, k,
                                               dtype_code);
}
