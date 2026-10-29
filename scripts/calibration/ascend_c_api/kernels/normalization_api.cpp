// Ascend C API-level benchmark for normalization APIs on dav-c220 / 910B3.

#include "kernel_operator.h"
#include "lib/normalization/layernorm.h"
#include "lib/normalization/normalize.h"

using namespace AscendC;

enum ApiId : int64_t {
  API_NORMALIZE = 401,
  API_LAYER_NORM = 402,
};

__aicore__ inline uint32_t AlignFloat8(uint32_t value) {
  return (value + 7u) / 8u * 8u;
}

__aicore__ inline LayerNormSeparateTiling MakeLayerNormTiling(uint32_t a_len,
                                                              uint32_t r_len,
                                                              uint32_t rwp) {
  const uint32_t mean_var_size = AlignFloat8(a_len);
  const uint32_t one_tmp_size = AlignFloat8(a_len * rwp);

  LayerNormSeparateTiling tiling;
  tiling.aLength = a_len;
  tiling.rLength = r_len;
  tiling.halfAddRepeatTimes = 0;
  tiling.rHeadLength = r_len;
  tiling.k2Rec = 0.03125f;
  tiling.k2RRec = 0.03125f;
  tiling.inputXSize = a_len * rwp;
  tiling.meanVarSize = a_len;
  tiling.numberOfTmpBuf = 3;
  tiling.varianceTmpTensorPos = 0;
  tiling.varianceTmpTensorSize = mean_var_size;
  tiling.tmpBufSize = mean_var_size + 3 * one_tmp_size;
  tiling.oneTmpSize = one_tmp_size;
  tiling.firstTmpStartPos = mean_var_size;
  tiling.secondTmpStartPos = mean_var_size + one_tmp_size;
  tiling.thirdTmpStartPos = mean_var_size + 2 * one_tmp_size;
  tiling.loopRound = 1;
  tiling.inputRoundSize = a_len * rwp;
  tiling.inputTailSize = 0;
  tiling.inputTailPos = 0;
  tiling.meanVarRoundSize = a_len;
  tiling.meanVarTailSize = 0;
  tiling.meanVarTailPos = 0;
  tiling.arCurLength = a_len * rwp;
  tiling.aCurLength = a_len;
  tiling.rValueBack = 0.03125f;
  return tiling;
}

template <typename T>
__aicore__ inline void RunNormApi(int64_t api_id, const LocalTensor<T>& output,
                                  const LocalTensor<float>& mean,
                                  const LocalTensor<float>& variance_or_rstd,
                                  const LocalTensor<float>& rstd,
                                  const LocalTensor<T>& src,
                                  const LocalTensor<T>& gamma,
                                  const LocalTensor<T>& beta,
                                  const LocalTensor<uint8_t>& tmp,
                                  uint32_t a_len, uint32_t r_len,
                                  uint32_t rwp) {
  NormalizePara npara = {a_len, r_len, rwp};
  if (api_id == API_NORMALIZE) {
    Normalize<T, T, false, NLCFG_NORM>(output, rstd, mean, variance_or_rstd,
                                       src, gamma, beta, tmp, 1e-5f, npara);
  } else if (api_id == API_LAYER_NORM) {
    LayerNormPara lpara = {a_len, r_len, rwp};
    LayerNormSeparateTiling tiling = MakeLayerNormTiling(a_len, r_len, rwp);
    LayerNorm<T, T, false, LNCFG_NORM>(output, mean, rstd, src, gamma, beta,
                                       1e-5f, tmp, lpara, tiling);
  }
}

template <typename T>
__aicore__ inline void KernelBody(__gm__ uint8_t* pool, uint64_t reps,
                                  int64_t api_id, uint32_t a_len,
                                  uint32_t r_len, uint32_t rwp) {
  const uint32_t count = a_len * rwp;
  const uint32_t bytes = count * sizeof(T);
  const uint32_t row_bytes = a_len * sizeof(float);
  const uint32_t tmp_bytes = (a_len + 8u * count + 1024u) * sizeof(float);
  const uint32_t stride = bytes * 5u + row_bytes * 3u + tmp_bytes;
  __gm__ uint8_t* base = pool + block_idx * static_cast<uint64_t>(stride);

  TPipe pipe;
  TBuf<TPosition::VECCALC> ubOut;
  TBuf<TPosition::VECCALC> ubSrc;
  TBuf<TPosition::VECCALC> ubGamma;
  TBuf<TPosition::VECCALC> ubBeta;
  TBuf<TPosition::VECCALC> ubMean;
  TBuf<TPosition::VECCALC> ubVar;
  TBuf<TPosition::VECCALC> ubRstd;
  TBuf<TPosition::VECCALC> ubTmp;
  pipe.InitBuffer(ubOut, bytes);
  pipe.InitBuffer(ubSrc, bytes);
  pipe.InitBuffer(ubGamma, bytes);
  pipe.InitBuffer(ubBeta, bytes);
  pipe.InitBuffer(ubMean, row_bytes);
  pipe.InitBuffer(ubVar, row_bytes);
  pipe.InitBuffer(ubRstd, row_bytes);
  pipe.InitBuffer(ubTmp, tmp_bytes);

  LocalTensor<T> output = ubOut.AllocTensor<T>();
  LocalTensor<T> src = ubSrc.AllocTensor<T>();
  LocalTensor<T> gamma = ubGamma.AllocTensor<T>();
  LocalTensor<T> beta = ubBeta.AllocTensor<T>();
  LocalTensor<float> mean = ubMean.AllocTensor<float>();
  LocalTensor<float> variance = ubVar.AllocTensor<float>();
  LocalTensor<float> rstd = ubRstd.AllocTensor<float>();
  LocalTensor<uint8_t> tmp = ubTmp.AllocTensor<uint8_t>();

  GlobalTensor<T> gmSrc;
  GlobalTensor<T> gmGamma;
  GlobalTensor<T> gmBeta;
  GlobalTensor<T> gmOut;
  GlobalTensor<float> gmMean;
  GlobalTensor<float> gmVar;
  gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base), count);
  gmGamma.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + bytes), count);
  gmBeta.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + bytes * 2u), count);
  gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + bytes * 3u), count);
  gmMean.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + bytes * 5u), a_len);
  gmVar.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + bytes * 5u + row_bytes), a_len);

  DataCopy(src, gmSrc, count);
  DataCopy(gamma, gmGamma, count);
  DataCopy(beta, gmBeta, count);
  DataCopy(mean, gmMean, a_len);
  DataCopy(variance, gmVar, a_len);
  PipeBarrier<PIPE_V>();

  for (uint64_t r = 0; r < reps; r++) {
    RunNormApi<T>(api_id, output, mean, variance, rstd, src, gamma, beta,
                  tmp, a_len, r_len, rwp);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(gmOut, output, count);
}

extern "C" __global__ __aicore__ void k_normalization_api(
    __gm__ uint8_t* pool, uint64_t reps, int64_t api_id, int64_t a_len,
    int64_t r_len, int64_t rwp, int64_t dtype_code) {
  if (dtype_code == 32) {
    KernelBody<float>(pool, reps, api_id, static_cast<uint32_t>(a_len),
                      static_cast<uint32_t>(r_len),
                      static_cast<uint32_t>(rwp));
  } else {
    KernelBody<half>(pool, reps, api_id, static_cast<uint32_t>(a_len),
                     static_cast<uint32_t>(r_len),
                     static_cast<uint32_t>(rwp));
  }
}

extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* pool,
                            uint64_t reps, int64_t api_id, int64_t a_len,
                            int64_t r_len, int64_t rwp, int64_t dtype_code) {
  k_normalization_api<<<blockDim, nullptr, stream>>>(
      pool, reps, api_id, a_len, r_len, rwp, dtype_code);
}
