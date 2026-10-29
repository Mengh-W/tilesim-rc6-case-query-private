// Ascend C API-level benchmark for proposal/index APIs on dav-c220 / 910B3.

#include "kernel_operator.h"
#include "lib/index/arithprogression.h"
#include "lib/select/selectwithbytesmask.h"

using namespace AscendC;

enum ApiId : int64_t {
  API_ARITH_PROGRESSION = 301,
  API_SORT32 = 302,
  API_SORT = 303,
  API_MRGSORT = 304,
  API_EXTRACT = 305,
  API_GATHER_MASK = 306,
  API_SELECT_WITH_BYTES_MASK = 307,
};

template <typename T>
__aicore__ inline void RunProposalApi(int64_t api_id,
                                      const LocalTensor<T>& dst,
                                      const LocalTensor<T>& src0,
                                      const LocalTensor<T>& src1,
                                      const LocalTensor<T>& src2,
                                      const LocalTensor<T>& src3,
                                      const LocalTensor<uint32_t>& index,
                                      const LocalTensor<uint8_t>& mask,
                                      const LocalTensor<uint8_t>& tmp,
                                      int32_t count,
                                      int32_t repeat_time) {
  if (api_id == API_ARITH_PROGRESSION) {
    ArithProgression<T>(dst, T(0), T(1), count);
  } else if (api_id == API_SORT32) {
    Sort32(dst, src0, index, repeat_time);
  } else if (api_id == API_SORT) {
    LocalTensor<T> tmp_t = tmp.template ReinterpretCast<T>();
    Sort<T, false>(dst, src0, index, tmp_t, repeat_time);
  } else if (api_id == API_MRGSORT) {
    const int32_t queue_stride = count * 8 / static_cast<int32_t>(sizeof(T));
    uint16_t lengths[4] = {
        static_cast<uint16_t>(count),
        static_cast<uint16_t>(count),
        static_cast<uint16_t>(count),
        static_cast<uint16_t>(count),
    };
    uint32_t sorted_num[4] = {0, 0, 0, 0};
    MrgSortSrcList<T> src_list(src0, src0[queue_stride],
                               src0[queue_stride * 2],
                               src0[queue_stride * 3]);
    MrgSort<T, false>(dst, src_list, lengths, sorted_num, 0b1111, repeat_time);
  } else if (api_id == API_EXTRACT) {
    Extract(dst, index, src0, repeat_time);
  } else if (api_id == API_GATHER_MASK) {
    uint64_t rsvd_cnt = 0;
    GatherMaskParams params(1, static_cast<uint16_t>(repeat_time), 8, 0);
    GatherMask(dst, src0, static_cast<uint8_t>(1), false, static_cast<uint32_t>(0), params, rsvd_cnt);
  } else if (api_id == API_SELECT_WITH_BYTES_MASK) {
    SelectWithBytesMaskShapeInfo info;
    info.firstAxis = 1;
    info.srcLastAxis = static_cast<uint32_t>(count);
    info.maskLastAxis = info.srcLastAxis;
    SelectWithBytesMask<T, uint8_t, true>(dst, src0, T(1), mask, tmp, info);
  }
}

__aicore__ inline void KernelBodyInt32(__gm__ uint8_t* pool, uint64_t reps,
                                       int64_t api_id, int32_t count) {
  const uint32_t bytes = static_cast<uint32_t>(count * sizeof(int32_t));
  const uint32_t stride = bytes * 2u;
  __gm__ uint8_t* base = pool + block_idx * static_cast<uint64_t>(stride);

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  pipe.InitBuffer(ubDst, bytes);
  LocalTensor<int32_t> dst = ubDst.AllocTensor<int32_t>();

  GlobalTensor<int32_t> gmOut;
  gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + bytes), count);

  for (uint64_t r = 0; r < reps; r++) {
    if (api_id == API_ARITH_PROGRESSION) {
      ArithProgression<int32_t>(dst, 0, 1, count);
    }
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, count);
}

template <typename T>
__aicore__ inline void KernelBody(__gm__ uint8_t* pool, uint64_t reps,
                                  int64_t api_id, int32_t count,
                                  int32_t repeat_time) {
  const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));
  const uint32_t proposal_bytes = static_cast<uint32_t>(count * 32u);
  const uint32_t tmp_bytes = static_cast<uint32_t>(count * sizeof(T) * 8u + 4096u);
  const uint32_t stride = proposal_bytes * 6u + count + tmp_bytes;
  __gm__ uint8_t* base = pool + block_idx * static_cast<uint64_t>(stride);

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubDst;
  TBuf<TPosition::VECCALC> ubSrc0;
  TBuf<TPosition::VECCALC> ubSrc1;
  TBuf<TPosition::VECCALC> ubSrc2;
  TBuf<TPosition::VECCALC> ubSrc3;
  TBuf<TPosition::VECCALC> ubIndex;
  TBuf<TPosition::VECCALC> ubMask;
  TBuf<TPosition::VECCALC> ubTmp;
  pipe.InitBuffer(ubDst, proposal_bytes);
  pipe.InitBuffer(ubSrc0, proposal_bytes);
  pipe.InitBuffer(ubSrc1, proposal_bytes);
  pipe.InitBuffer(ubSrc2, proposal_bytes);
  pipe.InitBuffer(ubSrc3, proposal_bytes);
  pipe.InitBuffer(ubIndex, proposal_bytes);
  pipe.InitBuffer(ubMask, static_cast<uint32_t>(count));
  pipe.InitBuffer(ubTmp, tmp_bytes);

  LocalTensor<T> dst = ubDst.AllocTensor<T>();
  LocalTensor<T> src0 = ubSrc0.AllocTensor<T>();
  LocalTensor<T> src1 = ubSrc1.AllocTensor<T>();
  LocalTensor<T> src2 = ubSrc2.AllocTensor<T>();
  LocalTensor<T> src3 = ubSrc3.AllocTensor<T>();
  LocalTensor<uint32_t> index = ubIndex.AllocTensor<uint32_t>();
  LocalTensor<uint8_t> mask = ubMask.AllocTensor<uint8_t>();
  LocalTensor<uint8_t> tmp = ubTmp.AllocTensor<uint8_t>();

  GlobalTensor<T> gm0;
  GlobalTensor<T> gm1;
  GlobalTensor<T> gm2;
  GlobalTensor<T> gm3;
  GlobalTensor<T> gmOut;
  GlobalTensor<uint32_t> gmIndex;
  GlobalTensor<uint8_t> gmMask;
  gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base), proposal_bytes / sizeof(T));
  gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + proposal_bytes), proposal_bytes / sizeof(T));
  gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + proposal_bytes * 2u), proposal_bytes / sizeof(T));
  gm3.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + proposal_bytes * 3u), proposal_bytes / sizeof(T));
  gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + proposal_bytes * 4u), proposal_bytes / sizeof(T));
  gmIndex.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(base + proposal_bytes * 5u),
                          proposal_bytes / sizeof(uint32_t));
  gmMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(base + proposal_bytes * 6u), count);

  DataCopy(src0, gm0, proposal_bytes / sizeof(T));
  DataCopy(src1, gm1, proposal_bytes / sizeof(T));
  DataCopy(src2, gm2, proposal_bytes / sizeof(T));
  DataCopy(src3, gm3, proposal_bytes / sizeof(T));
  DataCopy(index, gmIndex, proposal_bytes / sizeof(uint32_t));
  DataCopy(mask, gmMask, count);
  PipeBarrier<PIPE_V>();

  for (uint64_t r = 0; r < reps; r++) {
    RunProposalApi<T>(api_id, dst, src0, src1, src2, src3, index, mask, tmp, count, repeat_time);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, dst, proposal_bytes / sizeof(T));
}

extern "C" __global__ __aicore__ void k_proposal_index_api(
    __gm__ uint8_t* pool, uint64_t reps, int64_t api_id, int64_t count,
    int64_t dtype_code, int64_t repeat_time) {
  if (dtype_code == 32) {
    KernelBody<float>(pool, reps, api_id, static_cast<int32_t>(count),
                      static_cast<int32_t>(repeat_time));
  } else if (dtype_code == 100) {
    KernelBodyInt32(pool, reps, api_id, static_cast<int32_t>(count));
  } else {
    KernelBody<half>(pool, reps, api_id, static_cast<int32_t>(count),
                     static_cast<int32_t>(repeat_time));
  }
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps, int64_t api_id, int64_t count,
                            int64_t dtype_code, int64_t repeat_time) {
  k_proposal_index_api<<<blockDim, nullptr, stream>>>(
      pool, reps, api_id, count, dtype_code, repeat_time);
}
