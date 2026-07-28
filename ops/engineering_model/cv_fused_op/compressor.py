# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import MemLoc, DType, OpType, BackendType
from core.common import op_registry
from core.common.backend_config import OptimType, OptimConfig, TaskIndexConfig
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

TOKEN, HIDDEN, HEAD_DIM, COFF, CMP_RATIO, OUT_TC = T.define_symbol(6)
COFF_HEAD, REDUCE_SIZE, ROPE_HEAD_DIM = T.define_symbol(3)
M_BASE, D_BASE, CUBE_H_L1, CUBE_K_L0, LOOP_M_BASE = T.define_symbol(5)
VEC1_D_BASE, VEC1_TC_BASE, VEC2_M_BASE = T.define_symbol(3)
STATE_BLOCK_NUM, STATE_BLOCK_SIZE, STATE_COPY_ROWS = T.define_symbol(3)
X_TYPE, STATE_TYPE, OUT_TYPE = T.define_symbol(3)


def compressor_eng(
    x: Tensor(shape=[TOKEN, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.GM),
    wkv: Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.GM),
    wgate: Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.GM),
    state_cache: Tensor(shape=[STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    state_cache_out: Tensor(shape=[STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    ape: Tensor(shape=[CMP_RATIO, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    norm_weight: Tensor(shape=[HEAD_DIM], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    rope_sin: Tensor(shape=[OUT_TC, ROPE_HEAD_DIM], dtype=X_TYPE, mem_loc=MemLoc.GM),
    rope_cos: Tensor(shape=[OUT_TC, ROPE_HEAD_DIM], dtype=X_TYPE, mem_loc=MemLoc.GM),
    state_block_table: Tensor(shape=[1, 1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    cu_seqlens: Tensor(shape=[1, 1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    seq_used: Tensor(shape=[1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    start_pos: Tensor(shape=[], dtype=DType.INT32, mem_loc=MemLoc.GM),
    cache_mode: Tensor(shape=[1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    cmp_kv_out: Tensor(shape=[OUT_TC, HEAD_DIM], dtype=OUT_TYPE, mem_loc=MemLoc.GM),
    state_cache_gm_out: Tensor(shape=[STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    state_cache_out_gm_out: Tensor(shape=[STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
):
    """Engineering-reachable Compressor model following the AscendC perf kernel.

    The source kernel is a MIX kernel: AIC computes two MM1 paths (wkv and
    wgate), AIV performs grouped softmax/reduce, then RMSNorm/Rope/writeback.
    """
    mm1_kv = Tensor(shape=[TOKEN, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.GM)
    mm1_score = Tensor(shape=[TOKEN, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.GM)
    vec1_res = Tensor(shape=[OUT_TC, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.GM)

    mm1_loop_tiles = T.ceil(TOKEN / LOOP_M_BASE)
    with T.Task(name="compressor_mm1", range=[mm1_loop_tiles]) as ([m_i]):
        m_start = m_i * LOOP_M_BASE
        m_end = T.min((m_i + 1) * LOOP_M_BASE, TOKEN)
        m_size = m_end - m_start

        x_l1 = Tensor(shape=[LOOP_M_BASE, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.L1)
        wkv_l1 = Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.L1)
        wgate_l1 = Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.L1)
        kv_l0c = Tensor(shape=[LOOP_M_BASE, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.L0C)
        score_l0c = Tensor(shape=[LOOP_M_BASE, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.L0C)

        T.TileOp.copy(x_l1[0:m_size, :], x[m_start:m_end, :])
        T.TileOp.copy(wkv_l1, wkv)
        T.TileOp.copy(wgate_l1, wgate)
        T.TileOp.gemm(kv_l0c[0:m_size, :], x_l1[0:m_size, :], wkv_l1)
        T.TileOp.gemm(score_l0c[0:m_size, :], x_l1[0:m_size, :], wgate_l1)
        T.TileOp.copy(mm1_kv[m_start:m_end, :], kv_l0c[0:m_size, :])
        T.TileOp.copy(mm1_score[m_start:m_end, :], score_l0c[0:m_size, :])

    v1_tc_tiles = T.ceil(OUT_TC / VEC1_TC_BASE)
    v1_d_tiles = T.ceil(HEAD_DIM / VEC1_D_BASE)
    mm1_score_pack = Tensor(shape=[OUT_TC, HEAD_DIM, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.GM)
    mm1_kv_pack = Tensor(shape=[OUT_TC, HEAD_DIM, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.GM)
    with T.Task(name="compressor_vec1", range=[v1_tc_tiles, v1_d_tiles]) as ([tc_i, d_i]):
        tc_start = tc_i * VEC1_TC_BASE
        tc_end = T.min((tc_i + 1) * VEC1_TC_BASE, OUT_TC)
        d_start = d_i * VEC1_D_BASE
        d_end = T.min((d_i + 1) * VEC1_D_BASE, HEAD_DIM)
        tc_size = tc_end - tc_start
        d_size = d_end - d_start

        score = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.UB)
        kv = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.UB)
        softmax_max = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
        softmax_bc = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.UB)
        softmax_sum = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
        reduced = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE], dtype=DType.FP32, mem_loc=MemLoc.UB)

        # The GM layout is token-major while ColumnSoftMax reduces coff*cmpRatio
        # values for each output column. The view represents the source
        # block after the kernel's workspace-to-UB overlap packing.
        T.TileOp.copy(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                      mm1_score_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE])
        T.TileOp.copy(kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                      mm1_kv_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE])
        T.TileOp.add(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])

        T.TileOp.reduce_max(softmax_max[0:tc_size, 0:d_size, :],
                            score[0:tc_size, 0:d_size, 0:REDUCE_SIZE], axis=-1)
        T.TileOp.broadcast(softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                           softmax_max[0:tc_size, 0:d_size, :], axis=-1)
        T.TileOp.sub(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.exp(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.reduce_sum(softmax_sum[0:tc_size, 0:d_size, :],
                            score[0:tc_size, 0:d_size, 0:REDUCE_SIZE], axis=-1)
        T.TileOp.broadcast(softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                           softmax_sum[0:tc_size, 0:d_size, :], axis=-1)
        T.TileOp.div(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.mul(kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.reduce_sum(reduced[0:tc_size, 0:d_size],
                            kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE], axis=-1)
        T.TileOp.copy(vec1_res[tc_start:tc_end, d_start:d_end], reduced[0:tc_size, 0:d_size])

    v2_tiles = T.ceil(OUT_TC / VEC2_M_BASE)
    with T.Task(name="compressor_vec2", range=[v2_tiles]) as ([tc_i]):
        tc_start = tc_i * VEC2_M_BASE
        tc_end = T.min((tc_i + 1) * VEC2_M_BASE, OUT_TC)
        tc_size = tc_end - tc_start

        vec2_ub = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        norm = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        row_reduce = Tensor(shape=[VEC2_M_BASE, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
        row_bc = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        rope_tmp = Tensor(shape=[VEC2_M_BASE, ROPE_HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        out_ub = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=OUT_TYPE, mem_loc=MemLoc.UB)

        T.TileOp.copy(vec2_ub[0:tc_size, :], vec1_res[tc_start:tc_end, :])
        T.TileOp.mul(norm[0:tc_size, :], vec2_ub[0:tc_size, :], vec2_ub[0:tc_size, :])
        T.TileOp.reduce_sum(row_reduce[0:tc_size, :], norm[0:tc_size, :], axis=-1)
        T.TileOp.broadcast(row_bc[0:tc_size, :], row_reduce[0:tc_size, :], axis=-1)
        T.TileOp.sqrt(row_bc[0:tc_size, :], row_bc[0:tc_size, :])
        T.TileOp.div(norm[0:tc_size, :], vec2_ub[0:tc_size, :], row_bc[0:tc_size, :])
        T.TileOp.mul(norm[0:tc_size, :], norm[0:tc_size, :], norm_weight[:])

        T.TileOp.copy(rope_tmp[0:tc_size, :], norm[0:tc_size, 0:ROPE_HEAD_DIM])
        T.TileOp.mul(rope_tmp[0:tc_size, :], rope_tmp[0:tc_size, :], rope_cos[tc_start:tc_end, :])
        T.TileOp.mul(norm[0:tc_size, 0:ROPE_HEAD_DIM],
                     norm[0:tc_size, 0:ROPE_HEAD_DIM], rope_sin[tc_start:tc_end, :])
        T.TileOp.add(norm[0:tc_size, 0:ROPE_HEAD_DIM],
                     norm[0:tc_size, 0:ROPE_HEAD_DIM], rope_tmp[0:tc_size, :])
        T.TileOp.cast(out_ub[0:tc_size, :], norm[0:tc_size, :])
        T.TileOp.copy(cmp_kv_out[tc_start:tc_end, :], out_ub[0:tc_size, :])

    state_row_tiles = T.ceil(STATE_BLOCK_SIZE / STATE_COPY_ROWS)
    with T.Task(name="compressor_state_cache_writeback", range=[STATE_BLOCK_NUM, state_row_tiles]) as ([b_i, r_i]):
        row_start = r_i * STATE_COPY_ROWS
        row_end = T.min((r_i + 1) * STATE_COPY_ROWS, STATE_BLOCK_SIZE)
        row_size = row_end - row_start
        cache_ub = Tensor(shape=[1, STATE_COPY_ROWS, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.UB)
        cache_out_ub = Tensor(shape=[1, STATE_COPY_ROWS, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.UB)

        T.TileOp.copy(cache_ub[:, 0:row_size, :], state_cache[b_i:b_i + 1, row_start:row_end, :])
        T.TileOp.copy(state_cache_gm_out[b_i:b_i + 1, row_start:row_end, :], cache_ub[:, 0:row_size, :])
        T.TileOp.copy(cache_out_ub[:, 0:row_size, :], state_cache_out[b_i:b_i + 1, row_start:row_end, :])
        T.TileOp.copy(state_cache_out_gm_out[b_i:b_i + 1, row_start:row_end, :], cache_out_ub[:, 0:row_size, :])


def compressor_eng_vllm(
    x: Tensor(shape=[TOKEN, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.GM),
    wkv: Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.GM),
    wgate: Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.GM),
    state_cache: Tensor(shape=[STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    ape: Tensor(shape=[CMP_RATIO, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    norm_weight: Tensor(shape=[HEAD_DIM], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
    rope_sin: Tensor(shape=[OUT_TC, ROPE_HEAD_DIM], dtype=X_TYPE, mem_loc=MemLoc.GM),
    rope_cos: Tensor(shape=[OUT_TC, ROPE_HEAD_DIM], dtype=X_TYPE, mem_loc=MemLoc.GM),
    state_block_table: Tensor(shape=[1, 1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    cu_seqlens: Tensor(shape=[1, 1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    seq_used: Tensor(shape=[1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    start_pos: Tensor(shape=[1], dtype=DType.INT32, mem_loc=MemLoc.GM),
    cmp_kv_out: Tensor(shape=[OUT_TC, HEAD_DIM], dtype=OUT_TYPE, mem_loc=MemLoc.GM),
    state_cache_gm_out: Tensor(shape=[STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD], dtype=STATE_TYPE, mem_loc=MemLoc.GM),
):
    """Compressor arch35/vLLM TH-layout path.

    state_cache_gm_out exposes the whole paged cache tensor, while the kernel
    only updates rows selected by block table/start position. The model keeps
    the compute and current-token output path explicit and avoids expanding a
    full-cache copy over the storage shape.
    """
    mm1_kv = Tensor(shape=[TOKEN, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.GM)
    mm1_score = Tensor(shape=[TOKEN, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.GM)
    vec1_res = Tensor(shape=[OUT_TC, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.GM)

    mm1_loop_tiles = T.ceil(TOKEN / LOOP_M_BASE)
    with T.Task(name="compressor_mm1", range=[mm1_loop_tiles]) as ([m_i]):
        m_start = m_i * LOOP_M_BASE
        m_end = T.min((m_i + 1) * LOOP_M_BASE, TOKEN)
        m_size = m_end - m_start

        x_l1 = Tensor(shape=[LOOP_M_BASE, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.L1)
        wkv_l1 = Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.L1)
        wgate_l1 = Tensor(shape=[COFF_HEAD, HIDDEN], dtype=X_TYPE, mem_loc=MemLoc.L1)
        kv_l0c = Tensor(shape=[LOOP_M_BASE, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.L0C)
        score_l0c = Tensor(shape=[LOOP_M_BASE, COFF_HEAD], dtype=DType.FP32, mem_loc=MemLoc.L0C)

        T.TileOp.copy(x_l1[0:m_size, :], x[m_start:m_end, :])
        T.TileOp.copy(wkv_l1, wkv)
        T.TileOp.copy(wgate_l1, wgate)
        T.TileOp.gemm(kv_l0c[0:m_size, :], x_l1[0:m_size, :], wkv_l1)
        T.TileOp.gemm(score_l0c[0:m_size, :], x_l1[0:m_size, :], wgate_l1)
        T.TileOp.copy(mm1_kv[m_start:m_end, :], kv_l0c[0:m_size, :])
        T.TileOp.copy(mm1_score[m_start:m_end, :], score_l0c[0:m_size, :])

    v1_tc_tiles = T.ceil(OUT_TC / VEC1_TC_BASE)
    v1_d_tiles = T.ceil(HEAD_DIM / VEC1_D_BASE)
    mm1_score_pack = Tensor(shape=[OUT_TC, HEAD_DIM, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.GM)
    mm1_kv_pack = Tensor(shape=[OUT_TC, HEAD_DIM, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.GM)
    with T.Task(name="compressor_vec1", range=[v1_tc_tiles, v1_d_tiles]) as ([tc_i, d_i]):
        tc_start = tc_i * VEC1_TC_BASE
        tc_end = T.min((tc_i + 1) * VEC1_TC_BASE, OUT_TC)
        d_start = d_i * VEC1_D_BASE
        d_end = T.min((d_i + 1) * VEC1_D_BASE, HEAD_DIM)
        tc_size = tc_end - tc_start
        d_size = d_end - d_start

        score = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.UB)
        kv = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.UB)
        softmax_max = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
        softmax_bc = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE], dtype=DType.FP32, mem_loc=MemLoc.UB)
        softmax_sum = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
        reduced = Tensor(shape=[VEC1_TC_BASE, VEC1_D_BASE], dtype=DType.FP32, mem_loc=MemLoc.UB)

        T.TileOp.copy(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                      mm1_score_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE])
        T.TileOp.copy(kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                      mm1_kv_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE])
        T.TileOp.add(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.reduce_max(softmax_max[0:tc_size, 0:d_size, :],
                            score[0:tc_size, 0:d_size, 0:REDUCE_SIZE], axis=-1)
        T.TileOp.broadcast(softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                           softmax_max[0:tc_size, 0:d_size, :], axis=-1)
        T.TileOp.sub(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.exp(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.reduce_sum(softmax_sum[0:tc_size, 0:d_size, :],
                            score[0:tc_size, 0:d_size, 0:REDUCE_SIZE], axis=-1)
        T.TileOp.broadcast(softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                           softmax_sum[0:tc_size, 0:d_size, :], axis=-1)
        T.TileOp.div(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     softmax_bc[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.mul(kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                     score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.TileOp.reduce_sum(reduced[0:tc_size, 0:d_size],
                            kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE], axis=-1)
        T.TileOp.copy(vec1_res[tc_start:tc_end, d_start:d_end], reduced[0:tc_size, 0:d_size])

    v2_tiles = T.ceil(OUT_TC / VEC2_M_BASE)
    with T.Task(name="compressor_vec2", range=[v2_tiles]) as ([tc_i]):
        tc_start = tc_i * VEC2_M_BASE
        tc_end = T.min((tc_i + 1) * VEC2_M_BASE, OUT_TC)
        tc_size = tc_end - tc_start

        vec2_ub = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        norm = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        row_reduce = Tensor(shape=[VEC2_M_BASE, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
        row_bc = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        rope_tmp = Tensor(shape=[VEC2_M_BASE, ROPE_HEAD_DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
        out_ub = Tensor(shape=[VEC2_M_BASE, HEAD_DIM], dtype=OUT_TYPE, mem_loc=MemLoc.UB)

        T.TileOp.copy(vec2_ub[0:tc_size, :], vec1_res[tc_start:tc_end, :])
        T.TileOp.mul(norm[0:tc_size, :], vec2_ub[0:tc_size, :], vec2_ub[0:tc_size, :])
        T.TileOp.reduce_sum(row_reduce[0:tc_size, :], norm[0:tc_size, :], axis=-1)
        T.TileOp.broadcast(row_bc[0:tc_size, :], row_reduce[0:tc_size, :], axis=-1)
        T.TileOp.sqrt(row_bc[0:tc_size, :], row_bc[0:tc_size, :])
        T.TileOp.div(norm[0:tc_size, :], vec2_ub[0:tc_size, :], row_bc[0:tc_size, :])
        T.TileOp.mul(norm[0:tc_size, :], norm[0:tc_size, :], norm_weight[:])
        T.TileOp.copy(rope_tmp[0:tc_size, :], norm[0:tc_size, 0:ROPE_HEAD_DIM])
        T.TileOp.mul(rope_tmp[0:tc_size, :], rope_tmp[0:tc_size, :], rope_cos[tc_start:tc_end, :])
        T.TileOp.mul(norm[0:tc_size, 0:ROPE_HEAD_DIM],
                     norm[0:tc_size, 0:ROPE_HEAD_DIM], rope_sin[tc_start:tc_end, :])
        T.TileOp.add(norm[0:tc_size, 0:ROPE_HEAD_DIM],
                     norm[0:tc_size, 0:ROPE_HEAD_DIM], rope_tmp[0:tc_size, :])
        T.TileOp.cast(out_ub[0:tc_size, :], norm[0:tc_size, :])
        T.TileOp.copy(cmp_kv_out[tc_start:tc_end, :], out_ub[0:tc_size, :])


@op_registry.register(OpType.Compressor, BackendType.ENG)
class EngCompressor(EngineeringOperator):
    @property
    def operator_dsl(self):
        if len(self.op_input.input_shapes) == 12:
            return compressor_eng_vllm
        return compressor_eng

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        input_len = len(self.op_input.input_shapes)
        output_len = len(self.op_input.output_shapes)
        if (input_len, output_len) not in [(14, 3), (12, 2)]:
            raise ValueError(f"[EngOp.{EngCompressor.op_name}]: inputs/outputs len must be 14/3 or 12/2")
        if self.op_input.input_shapes[0][1] != self.op_input.input_shapes[1][1]:
            raise ValueError(f"[EngOp.{EngCompressor.op_name}]: hidden size must match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        token = input_shapes[0][0]
        hidden = input_shapes[0][1]
        head_dim = output_shapes[0][1]
        coff_head = input_shapes[1][0]
        coff = max(1, coff_head // head_dim)
        # The arch35/vLLM kernel uses one state-cache input and one state-cache
        # output, so ape/norm/rope shift left by one position versus older data.
        ape_idx = 4 if len(input_shapes) == 12 else 5
        rope_sin_idx = 6 if len(input_shapes) == 12 else 7
        cmp_ratio = input_shapes[ape_idx][0]
        out_tc = output_shapes[0][0]
        rope_head_dim = input_shapes[rope_sin_idx][1]
        state_block_num = input_shapes[3][0]
        state_block_size = input_shapes[3][1]

        # From arch22 SetInnerSplitInfo and CompressorBlockCubePerf.
        m_base = 128 if coff == 2 else 256
        d_base = 64
        d_basic_block_num = max(1, head_dim // d_base)
        core_group_num = max(1, self.op_input.aic_core_num // d_basic_block_num)
        loop_m_base = m_base * core_group_num
        cube_h_l1 = 256
        cube_k_l0 = 128

        # From CalcGroupInfo/CalcTilingStrategy and the 32KB Vec1 UB block.
        vec_core_num = max(1, self.op_input.aiv_core_num)
        if cmp_ratio >= 128:
            vec1_d_base = max(8, head_dim // min(32, 2 ** math.ceil(math.log2(max(1, math.ceil(vec_core_num / 4))))))
        else:
            vec1_d_base = head_dim
        reduce_size = coff * cmp_ratio
        vec1_tc_base = max(1, (32 * 1024) // (reduce_size * vec1_d_base * DType.FP32.size))

        # From CompressorBlockVectorPerf::ComputeVec2.
        vec2_m_base = max(1, (32 * 1024) // (head_dim * DType.FP32.size))

        return {
            "TOKEN": token,
            "HIDDEN": hidden,
            "HEAD_DIM": head_dim,
            "COFF": coff,
            "CMP_RATIO": cmp_ratio,
            "OUT_TC": out_tc,
            "COFF_HEAD": coff_head,
            "REDUCE_SIZE": reduce_size,
            "ROPE_HEAD_DIM": rope_head_dim,
            "M_BASE": m_base,
            "D_BASE": d_base,
            "CUBE_H_L1": cube_h_l1,
            "CUBE_K_L0": cube_k_l0,
            "LOOP_M_BASE": loop_m_base,
            "VEC1_D_BASE": vec1_d_base,
            "VEC1_TC_BASE": vec1_tc_base,
            "VEC2_M_BASE": vec2_m_base,
            "STATE_BLOCK_NUM": state_block_num,
            "STATE_BLOCK_SIZE": state_block_size,
            "STATE_COPY_ROWS": max(1, (32 * 1024) // (coff_head * input_dtypes[3].size)),
            "X_TYPE": input_dtypes[0],
            "STATE_TYPE": input_dtypes[3],
            "OUT_TYPE": output_dtypes[0],
        }

    def _set_optim_config(self) -> OptimConfig:
        task_index_configs = {
            "compressor_mm1": [
                TaskIndexConfig(index_name="m_i", seq_num=0, split_core_stride=-1, enable_swizzle=False),
            ],
            "compressor_vec1": [
                TaskIndexConfig(index_name="tc_i", seq_num=0, split_core_stride=-1, enable_swizzle=False),
                TaskIndexConfig(index_name="d_i", seq_num=1, split_core_stride=1, enable_swizzle=False),
            ],
            "compressor_vec2": [
                TaskIndexConfig(index_name="tc_i", seq_num=0, split_core_stride=-1, enable_swizzle=False),
            ],
            "compressor_state_cache_writeback": [
                TaskIndexConfig(index_name="b_i", seq_num=0, split_core_stride=-1, enable_swizzle=False),
                TaskIndexConfig(index_name="r_i", seq_num=1, split_core_stride=1, enable_swizzle=False),
            ],
        }
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=self.op_input.param.tuning_candidates or None,
            task_index_config=task_index_configs,
        )

    def run(self):
        result = super().run()
        if result is None:
            return result

        shape = self._dynamic_shape_assign()
        d_basic_block_num = max(1, shape["HEAD_DIM"] // shape["D_BASE"])
        core_group_num = max(1, self.op_input.aic_core_num // d_basic_block_num)

        # The DSL task graph above expresses source loop bodies, while the
        # AscendC MIX kernel executes the loop body over the d-block lanes and
        # m-axis core groups described by CalcSplitCoreInfo().
        aic_parallel = max(d_basic_block_num, core_group_num)
        if shape["COFF"] == 1:
            # The non-overlap C128 path has no coff tail-cache overlap and the
            # perf kernel exposes both the d lanes and m groups in the loop body.
            aic_parallel += core_group_num

        for attr in ("aic_time", "aic_cube_time", "aic_mte1_time", "aic_mte2_time", "aic_fixpipe_time"):
            setattr(result, attr, getattr(result, attr) / aic_parallel)

        # Vec1 handles a full head in one group for the C4Li head=128 path; for
        # head=512 paths, the kernel distributes the vector work over d lanes.
        aiv_parallel = d_basic_block_num if shape["HEAD_DIM"] > 128 else 1
        for attr in ("aiv_time", "aiv_vec_time", "aiv_mte2_time", "aiv_mte3_time"):
            setattr(result, attr, getattr(result, attr) / aiv_parallel)

        result.aic_time = max(result.aic_cube_time, result.aic_mte1_time, result.aic_mte2_time, result.aic_fixpipe_time)
        result.aiv_time = max(result.aiv_vec_time, result.aiv_mte2_time, result.aiv_mte3_time)
        result.latency = max(result.aic_time, result.aiv_time)
        result.aic_cycles = int(result.aic_cycles / aic_parallel)
        result.aiv_cycles = int(result.aiv_cycles / aiv_parallel)
        return result
