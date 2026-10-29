// Ascend C TopK API-level benchmark for dav-c220 / 910B3.

#include "kernel_operator.h"
#include "lib/sort/topk.h"

using namespace AscendC;

__aicore__ inline TopkTiling MakeTopKTiling() {
  TopkTiling tiling;
  tiling.tmpLocalSize = 128;
  tiling.allDataSize = 128;
  tiling.innerDataSize = 0;
  tiling.sortRepeat = 1;
  tiling.mrgSortRepeat = 1;
  tiling.kAlignFourBytes = 16;
  tiling.kAlignTwoBytes = 16;
  tiling.maskOffset = 64;
  tiling.maskVreducev2FourBytes = 32;
  tiling.maskVreducev2TwoBytes = 64;
  tiling.mrgSortSrc1offset = 2;
  tiling.mrgSortSrc2offset = 4;
  tiling.mrgSortSrc3offset = 6;
  tiling.mrgSortTwoQueueSrc1Offset = 2;
  tiling.mrgFourQueueTailPara1 = 64;
  tiling.mrgFourQueueTailPara2 = 1;
  tiling.srcIndexOffset = 0;
  tiling.copyUbToUbBlockCount = 1;
  tiling.topkMrgSrc1MaskSizeOffset = 0;
  tiling.topkNSmallSrcIndexOffset = 0;
  return tiling;
}

template <typename T>
__aicore__ inline void KernelBody(__gm__ uint8_t* pool, uint64_t reps) {
  constexpr int32_t outter = 4;
  constexpr int32_t inner = 32;
  constexpr int32_t k = 4;
  constexpr int32_t count = outter * inner;
  constexpr int32_t dst_count = outter * 16;
  const uint32_t src_bytes = count * sizeof(T);
  const uint32_t dst_bytes = dst_count * sizeof(T);
  const uint32_t idx_bytes = count * sizeof(int32_t);
  const uint32_t tmp_bytes = 128u * sizeof(T) + 1024u;
  const uint32_t finish_bytes = outter * sizeof(bool) + 32u;
  const uint32_t stride = src_bytes + dst_bytes + idx_bytes * 2u + tmp_bytes + finish_bytes;
  __gm__ uint8_t* base = pool + block_idx * static_cast<uint64_t>(stride);

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubSrc;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrcIndex;
  TBuf<TPosition::VECCALC> ubDstIndex;
  TBuf<TPosition::VECCALC> ubFinish;
  TBuf<TPosition::VECCALC> ubTmp;
  pipe.InitBuffer(ubSrc, src_bytes);
  pipe.InitBuffer(ubDst, dst_bytes);
  pipe.InitBuffer(ubSrcIndex, idx_bytes);
  pipe.InitBuffer(ubDstIndex, idx_bytes);
  pipe.InitBuffer(ubFinish, finish_bytes);
  pipe.InitBuffer(ubTmp, tmp_bytes);

  LocalTensor<T> src = ubSrc.AllocTensor<T>();
  LocalTensor<T> dst = ubDst.AllocTensor<T>();
  LocalTensor<int32_t> src_index = ubSrcIndex.AllocTensor<int32_t>();
  LocalTensor<int32_t> dst_index = ubDstIndex.AllocTensor<int32_t>();
  LocalTensor<bool> finish = ubFinish.AllocTensor<bool>();
  LocalTensor<uint8_t> tmp = ubTmp.AllocTensor<uint8_t>();

  GlobalTensor<T> gmSrc;
  GlobalTensor<T> gmOut;
  GlobalTensor<int32_t> gmIndex;
  gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base), count);
  gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + src_bytes), dst_count);
  gmIndex.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + src_bytes + dst_bytes), count);

  DataCopy(src, gmSrc, count);
  DataCopy(src_index, gmIndex, count);
  PipeBarrier<PIPE_V>();

  TopkTiling tiling = MakeTopKTiling();
  TopKInfo info = {outter, inner, inner};
  for (uint64_t r = 0; r < reps; r++) {
    TopK<T, false, false, false, TopKMode::TOPK_NORMAL>(
        dst, dst_index, src, src_index, finish, tmp, k, tiling, info, true);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, dst_count);
}

extern "C" __global__ __aicore__ void k_topk_api(__gm__ uint8_t* pool,
                                                 uint64_t reps,
                                                 int64_t dtype_code) {
  if (dtype_code == 32) {
    KernelBody<float>(pool, reps);
  } else {
    KernelBody<half>(pool, reps);
  }
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps, int64_t dtype_code) {
  k_topk_api<<<blockDim, nullptr, stream>>>(pool, reps, dtype_code);
}
