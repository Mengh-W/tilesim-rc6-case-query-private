# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType, VecOpType, CycleType
from core.common.op_registry import op_registry
from core.config.arc_spec import load_arc_config
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

BS, HC, HC_ALIGN, HC_MIX, D, ROW_FACTOR, USED_CORE, ROW_LOOP, D_FACTOR, D_LOOP = T.define_symbol(10)
dtype_x, dtype_y = T.define_symbol(2)


def hc_pre_sinkhorn_l0(
    mixes: Tensor(shape=[BS, HC_MIX], dtype=DType.FP32, mem_loc=MemLoc.GM),
    inv_rms: Tensor(shape=[BS, 1], dtype=DType.FP32, mem_loc=MemLoc.GM),
    hc_scale: Tensor(shape=[3], dtype=DType.FP32, mem_loc=MemLoc.GM),
    hc_base: Tensor(shape=[HC_MIX], dtype=DType.FP32, mem_loc=MemLoc.GM),
    x: Tensor(shape=[BS, HC, D], dtype=dtype_x, mem_loc=MemLoc.GM),
    y_out: Tensor(shape=[BS, D], dtype=dtype_y, mem_loc=MemLoc.GM),
    post_out: Tensor(shape=[BS, HC], dtype=DType.FP32, mem_loc=MemLoc.GM),
    comb_out: Tensor(shape=[BS, HC, HC], dtype=DType.FP32, mem_loc=MemLoc.GM),
):
    mix01 = Tensor(shape=[ROW_FACTOR, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mix_pre = Tensor(shape=[ROW_FACTOR, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mix_post = Tensor(shape=[ROW_FACTOR, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mix_comb = Tensor(shape=[ROW_FACTOR, HC, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    inv = Tensor(shape=[ROW_FACTOR, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    inv_bc = Tensor(shape=[ROW_FACTOR, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    inv_comb_bc = Tensor(shape=[ROW_FACTOR, HC, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    base_hc = Tensor(shape=[HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    base_comb = Tensor(shape=[HC, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    x_tile = Tensor(shape=[ROW_FACTOR, HC, D_FACTOR], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[ROW_FACTOR, HC, D_FACTOR], dtype=DType.FP32, mem_loc=MemLoc.UB)
    pre_bc_d = Tensor(shape=[ROW_FACTOR, HC, D_FACTOR], dtype=DType.FP32, mem_loc=MemLoc.UB)
    weighted = Tensor(shape=[ROW_FACTOR, HC, D_FACTOR], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_fp32 = Tensor(shape=[ROW_FACTOR, D_FACTOR], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[ROW_FACTOR, D_FACTOR], dtype=dtype_y, mem_loc=MemLoc.UB)

    reduce_row = Tensor(shape=[ROW_FACTOR, HC, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    reduce_col = Tensor(shape=[ROW_FACTOR, 1, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    reduce_bc = Tensor(shape=[ROW_FACTOR, HC, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)

    with T.Task(name="hc_pre_sinkhorn_pre", range=[USED_CORE, ROW_LOOP]) as ([c, r]):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start

        mix_valid = mix_pre[0:row_size, :]
        inv_valid = inv[0:row_size, :]
        inv_bc_valid = inv_bc[0:row_size, :]

        T.TileOp.copy(mix_valid, mixes[row_start:row_end, 0:HC])
        T.TileOp.copy(inv_valid, inv_rms[row_start:row_end, :])
        T.TileOp.copy(base_hc, hc_base[0:HC])
        T.TileOp.broadcast(inv_bc_valid, inv_valid, axis=-1)
        T.TileOp.mul(mix_valid, mix_valid, inv_bc_valid)
        T.TileOp.mul(mix_valid, mix_valid, one)
        T.TileOp.add(mix_valid, mix_valid, base_hc)
        T.TileOp.mul(mix_valid, mix_valid, one)
        T.TileOp.exp(mix_valid, mix_valid)
        T.TileOp.add(mix_valid, mix_valid, one)
        T.TileOp.div(mix_valid, one, mix_valid)
        T.TileOp.add(mix_valid, mix_valid, one)

    with T.Task(name="hc_pre_sinkhorn_y", range=[USED_CORE, ROW_LOOP, D_LOOP]) as ([c, r, d_i]):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start
        d_start = d_i * D_FACTOR
        d_end = T.min(d_start + D_FACTOR, D)
        d_size = d_end - d_start

        x_valid = x_tile[0:row_size, :, 0:d_size]
        x_fp32_valid = x_fp32[0:row_size, :, 0:d_size]
        pre_valid = mix01[0:row_size, :]
        pre_bc_valid = pre_bc_d[0:row_size, :, 0:d_size]
        weighted_valid = weighted[0:row_size, :, 0:d_size]
        y_fp32_valid = y_fp32[0:row_size, 0:d_size]
        y_valid = y_tile[0:row_size, 0:d_size]

        T.TileOp.copy(pre_valid, mixes[row_start:row_end, 0:HC])
        T.TileOp.copy(x_valid, x[row_start:row_end, :, d_start:d_end])
        T.TileOp.cast(x_fp32_valid, x_valid)
        T.TileOp.broadcast(pre_bc_valid, pre_valid, axis=-1)
        T.TileOp.mul(weighted_valid, x_fp32_valid, pre_bc_valid)
        T.TileOp.reduce_sum(y_fp32_valid, weighted_valid, axis=1)
        T.TileOp.cast(y_valid, y_fp32_valid)
        T.TileOp.copy(y_out[row_start:row_end, d_start:d_end], y_valid)

    with T.Task(name="hc_pre_sinkhorn_post", range=[USED_CORE, ROW_LOOP]) as ([c, r]):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start

        post_valid = mix_post[0:row_size, :]
        inv_valid = inv[0:row_size, :]
        inv_bc_valid = inv_bc[0:row_size, :]

        T.TileOp.copy(post_valid, mixes[row_start:row_end, HC:2 * HC])
        T.TileOp.copy(inv_valid, inv_rms[row_start:row_end, :])
        T.TileOp.copy(base_hc, hc_base[HC:2 * HC])
        T.TileOp.broadcast(inv_bc_valid, inv_valid, axis=-1)
        T.TileOp.mul(post_valid, post_valid, inv_bc_valid)
        T.TileOp.mul(post_valid, post_valid, one)
        T.TileOp.add(post_valid, post_valid, base_hc)
        T.TileOp.mul(post_valid, post_valid, one)
        T.TileOp.exp(post_valid, post_valid)
        T.TileOp.add(post_valid, post_valid, one)
        T.TileOp.div(post_valid, one, post_valid)
        T.TileOp.mul(post_valid, post_valid, one)
        T.TileOp.copy(post_out[row_start:row_end, :], post_valid)

    with T.Task(name="hc_pre_sinkhorn_comb", range=[USED_CORE, ROW_LOOP]) as ([c, r]):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start

        comb_valid = mix_comb[0:row_size, :, :]
        inv_valid = inv[0:row_size, :]
        inv_comb_valid = inv_comb_bc[0:row_size, :, :]
        row_reduce_valid = reduce_row[0:row_size, :, :]
        col_reduce_valid = reduce_col[0:row_size, :, :]
        bc_valid = reduce_bc[0:row_size, :, :]

        T.TileOp.copy(comb_valid, mixes[row_start:row_end, 2 * HC:HC_MIX])
        T.TileOp.copy(inv_valid, inv_rms[row_start:row_end, :])
        T.TileOp.copy(base_comb, hc_base[2 * HC:HC_MIX])
        T.TileOp.broadcast(inv_comb_valid, inv_valid, axis=-1)
        T.TileOp.mul(comb_valid, comb_valid, inv_comb_valid)
        T.TileOp.mul(comb_valid, comb_valid, one)
        T.TileOp.add(comb_valid, comb_valid, base_comb)

        T.TileOp.reduce_max(row_reduce_valid, comb_valid, axis=-1)
        T.TileOp.broadcast(bc_valid, row_reduce_valid, axis=-1)
        T.TileOp.sub(comb_valid, comb_valid, bc_valid)
        T.TileOp.exp(comb_valid, comb_valid)
        T.TileOp.reduce_sum(row_reduce_valid, comb_valid, axis=-1)
        T.TileOp.add(row_reduce_valid, row_reduce_valid, one)
        T.TileOp.broadcast(bc_valid, row_reduce_valid, axis=-1)
        T.TileOp.div(comb_valid, comb_valid, bc_valid)
        T.TileOp.add(comb_valid, comb_valid, one)
        T.TileOp.reduce_sum(col_reduce_valid, comb_valid, axis=1)
        T.TileOp.add(col_reduce_valid, col_reduce_valid, one)
        T.TileOp.broadcast(bc_valid, col_reduce_valid, axis=1)
        T.TileOp.div(comb_valid, comb_valid, bc_valid)

        for _ in range(19):
            T.TileOp.reduce_sum(row_reduce_valid, comb_valid, axis=-1)
            T.TileOp.add(row_reduce_valid, row_reduce_valid, one)
            T.TileOp.broadcast(bc_valid, row_reduce_valid, axis=-1)
            T.TileOp.div(comb_valid, comb_valid, bc_valid)
            T.TileOp.reduce_sum(col_reduce_valid, comb_valid, axis=1)
            T.TileOp.add(col_reduce_valid, col_reduce_valid, one)
            T.TileOp.broadcast(bc_valid, col_reduce_valid, axis=1)
            T.TileOp.div(comb_valid, comb_valid, bc_valid)

        T.TileOp.copy(comb_out[row_start:row_end, :, :], comb_valid)


@op_registry.register(OpType.HcPreSinkhorn, BackendType.ENG)
class EngHcPreSinkhorn(EngineeringOperator):
    """Engineering DSL model for the AscendC HcPreSinkhorn perf path."""

    # These are not profiling-fitted latency coefficients. They count the
    # source-level PipeBarrier<PIPE_V>() intervals that are not represented by
    # the current DSL frontend: T.TileOp.barrier() is currently a no-op, while
    # the plain vector cost model only charges INTERVAL_CYCLES when a barrier
    # reaches the backend context.
    #
    # The counts below are per representative row * dLoop unit and are grouped
    # by the AscendC helper that introduces the barrier:
    # - ProcessPre: MulABLastDimBrcInline, Muls, SigmoidPerf, final Adds.
    # - ProcessY: CastTwoDim in/out, MulABLastDimBrcInline, ReduceSumARAPerf.
    # - ProcessPost: MulABLastDimBrcInline, Muls, SigmoidPerf, final Muls.
    # - Comb init: scale/base, SoftmaxFP32Perf, first row/column normalize.
    # - Comb iter: row normalize + column normalize in each Sinkhorn iteration.
    #
    # Keeping this as source-counted interval compensation preserves the fast
    # representative-row model while avoiding a direct us-level fit to profiling.
    _PRE_PIPE_V_INTERVAL_DELTA = 4
    _Y_PIPE_V_INTERVAL_DELTA = 9
    _POST_PIPE_V_INTERVAL_DELTA = 4
    _COMB_INIT_PIPE_V_INTERVAL_DELTA = 12
    _COMB_ITER_PIPE_V_INTERVAL_DELTA = 3
    _PIPE_V_INTERVAL_DELTA = (
        _PRE_PIPE_V_INTERVAL_DELTA
        + _Y_PIPE_V_INTERVAL_DELTA
        + _POST_PIPE_V_INTERVAL_DELTA
        + _COMB_INIT_PIPE_V_INTERVAL_DELTA
        + 19 * _COMB_ITER_PIPE_V_INTERVAL_DELTA
    )

    @property
    def operator_dsl(self):
        return hc_pre_sinkhorn_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            return
        if len(self.op_input.input_shapes) != 5:
            raise ValueError(f"[EngOp.{EngHcPreSinkhorn.op_name}]: inputs len must be 5")
        if len(self.op_input.output_shapes) != 3:
            raise ValueError(f"[EngOp.{EngHcPreSinkhorn.op_name}]: outputs len must be 3")
        if len(self.op_input.input_shapes[0]) not in (2, 3):
            raise ValueError(f"[EngOp.{EngHcPreSinkhorn.op_name}]: mixes must be 2D or 3D")

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=self.op_input.param.tuning_candidates or None,
            task_index_config={
                "hc_pre_sinkhorn_pre": [
                    TaskIndexConfig(index_name="c", seq_num=0, split_core_stride=-1, enable_swizzle=False),
                    TaskIndexConfig(index_name="r", seq_num=1, split_core_stride=1, enable_swizzle=False),
                ],
                "hc_pre_sinkhorn_y": [
                    TaskIndexConfig(index_name="c", seq_num=0, split_core_stride=-1, enable_swizzle=False),
                    TaskIndexConfig(index_name="r", seq_num=1, split_core_stride=1, enable_swizzle=False),
                    TaskIndexConfig(index_name="d", seq_num=2, split_core_stride=1, enable_swizzle=False),
                ],
                "hc_pre_sinkhorn_post": [
                    TaskIndexConfig(index_name="c", seq_num=0, split_core_stride=-1, enable_swizzle=False),
                    TaskIndexConfig(index_name="r", seq_num=1, split_core_stride=1, enable_swizzle=False),
                ],
                "hc_pre_sinkhorn_comb": [
                    TaskIndexConfig(index_name="c", seq_num=0, split_core_stride=-1, enable_swizzle=False),
                    TaskIndexConfig(index_name="r", seq_num=1, split_core_stride=1, enable_swizzle=False),
                ],
            },
        )

    @staticmethod
    def _ceil_div(num: int, den: int) -> int:
        return (num + den - 1) // den if den else num

    @staticmethod
    def _round_up(num: int, align: int) -> int:
        return EngHcPreSinkhorn._ceil_div(num, align) * align if align else num

    @staticmethod
    def _down_align(num: int, align: int) -> int:
        return (num // align) * align if align else num

    def _ub_size(self) -> int:
        _, ub_size = load_arc_config(self.op_input.accelerator).lookup_cache_size(MemLoc.UB)
        return int(ub_size)

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            bs = int(self.op_input.input_dict["bs"])
            hc = int(self.op_input.input_dict["hc"])
            d = int(self.op_input.input_dict["d"])
            hc_mix = (2 + hc) * hc
            input_dtype = DType.from_str(self.op_input.input_dict["input_dtype"])
            output_dtype = DType.from_str(self.op_input.input_dict.get("output_dtype", self.op_input.input_dict["input_dtype"]))
        else:
            mix_shape = self.op_input.input_shapes[0]
            if len(mix_shape) == 3:
                bs = mix_shape[0] * mix_shape[1]
                hc_mix = mix_shape[2]
            else:
                bs, hc_mix = mix_shape
            x_shape = self.op_input.input_shapes[4]
            hc = x_shape[-2]
            d = x_shape[-1]
            input_dtype = self.op_input.input_dtypes[4]
            output_dtype = self.op_input.output_dtypes[0]

        core_num = max(1, self.op_input.aiv_core_num)
        row_of_former_block = self._ceil_div(bs, core_num)
        used_core = min(self._ceil_div(bs, row_of_former_block), core_num)
        hc_align = self._round_up(hc, 32 // DType.FP32.size)
        ub_size = self._ub_size()
        double_buffer = 2

        row_factor_for_tiling = 1
        mix0 = row_factor_for_tiling * hc_align * DType.FP32.size * double_buffer
        mix1 = mix0
        mix2 = row_factor_for_tiling * hc * hc_align * DType.FP32.size * double_buffer
        rsqrt = self._round_up(row_factor_for_tiling, 32 // DType.FP32.size) * DType.FP32.size * double_buffer
        post = row_factor_for_tiling * hc_align * DType.FP32.size * double_buffer
        comb = row_factor_for_tiling * hc * hc_align * DType.FP32.size * double_buffer
        base_buf = (hc_align + hc_align + hc * hc_align) * DType.FP32.size
        row_brcb = self._round_up(row_factor_for_tiling, 8) * 32
        hc_brcb = self._round_up(row_factor_for_tiling * hc_align, 8) * 32
        reduce = row_factor_for_tiling * hc_align * DType.FP32.size
        used_without_d = mix0 + mix1 + mix2 + rsqrt + post + comb + base_buf + row_brcb + hc_brcb + reduce
        ub_remain = max(1, ub_size - used_without_d)
        base = 2
        while True:
            d_factor_source = self._ceil_div(d, base)
            x_size = row_factor_for_tiling * hc * self._round_up(d_factor_source, 16) * input_dtype.size * double_buffer
            y_size = row_factor_for_tiling * self._round_up(d_factor_source, 16) * output_dtype.size * double_buffer
            x_cast = row_factor_for_tiling * hc * self._round_up(d_factor_source, 8) * DType.FP32.size
            y_cast = row_factor_for_tiling * self._round_up(d_factor_source, 8) * DType.FP32.size
            if x_size + y_size + x_cast + y_cast <= ub_remain:
                break
            base += 1
        if d_factor_source > 32:
            d_factor_source = self._down_align(d_factor_source, 32)
        d_loop_source = self._ceil_div(d, d_factor_source)

        row_factor = 1
        d_factor = d

        row_factor = max(1, row_factor)
        d_loop = 1
        row_loop = 1

        return {
            "BS": 1,
            "HC": hc,
            "HC_ALIGN": hc_align,
            "HC_MIX": hc_mix,
            "D": d,
            "ROW_FACTOR": row_factor,
            "USED_CORE": 1,
            "ROW_LOOP": row_loop,
            "D_FACTOR": d_factor,
            "D_LOOP": d_loop,
            "ROW_LOOP_SCALE": row_of_former_block,
            "D_LOOP_SCALE": d_loop_source,
            "USED_CORE_REAL": used_core,
            "dtype_x": input_dtype,
            "dtype_y": output_dtype,
        }

    def run(self):
        result = super().run()
        if result is None:
            return result
        shape = self._dynamic_shape_assign()
        scale = max(1, shape["ROW_LOOP_SCALE"]) * max(1, shape["D_LOOP_SCALE"])
        for attr in ("latency", "aiv_time", "aiv_vec_time", "aiv_mte2_time", "aiv_mte3_time", "aiv_cycles"):
            setattr(result, attr, getattr(result, attr) * scale)
        # Convert the missing source-level PIPE_V intervals through the active
        # architecture config instead of hard-coding a time value. For 910B4-1
        # this reads the FP32 VADD interval cycle from vec_cycle_910B1.csv and
        # divides by the configured clock frequency.
        pipe_v_interval = self._pipe_v_interval_latency() * self._PIPE_V_INTERVAL_DELTA * scale
        result.latency += pipe_v_interval
        result.aiv_time += pipe_v_interval
        result.aiv_vec_time += pipe_v_interval
        return result

    def _pipe_v_interval_latency(self) -> float:
        arc_config = load_arc_config(self.op_input.accelerator)
        interval_cycles = arc_config.lookup_vec_cycle(VecOpType.VADD, DType.FP32, CycleType.INTERVAL_CYCLES)
        return interval_cycles / arc_config.clock_freq
