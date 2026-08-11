# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.common.entity import CoreType, DType, MemLoc, ResultKey, TensorData, VecOpType

# Constants mirror CANN ops-transformer/moe/moe_token_unpermute:
# op_host/moe_token_unpermute_tiling.h and op_kernel/moe_token_unpermute.h.
BLOCK_BYTES = 32
FLOAT_DATA_SIZE = 4
MIN_BUFFER_NUM = 2
MAX_BUFFER_NUM = 4
ALIGN_512 = 512
ALIGN_256 = 256
QUE_NUM = 2
CAST_NUM = 2
RESERVE_SPACE = 5120


def _ceil_div(x: int, y: int) -> int:
    return 0 if y == 0 else math.ceil(x / y)


def _safe_div(x: int, y: int) -> int:
    return 0 if y == 0 else x // y


def _align_n(x: int, n: int) -> int:
    return (x + n - 1) & ~(n - 1)


def _result(mte2: float, vec: float, mte3: float, cycles: float) -> dict[ResultKey, float]:
    total = mte2 + vec + mte3
    return {
        ResultKey.CORE_TIME: total,
        ResultKey.AIV_TIME: total,
        ResultKey.VEC_TIME: vec,
        ResultKey.MTE2_TIME_AIV: mte2,
        ResultKey.MTE3_TIME: mte3,
        ResultKey.L2_MISS_RATE: 0,
        ResultKey.AIV_TOTAL_CYCLES: cycles,
    }


class MoeTokenUnpermute(BasicOperatorModel):
    """910B classic ENG model for CANN MoeTokenUnpermute.

    The model follows the non-arch35 CANN tiler and kernel: split output tokens
    across AIV cores, split hidden by UB capacity, then for each output token
    read top-k indices/probs, gather token fragments, optionally cast/multiply,
    accumulate and copy the result back to GM.
    """

    def __init__(
            self,
            input_precision: DType,
            output_precision: DType,
            input_dtypes: list[DType] = None,
            output_shape=None,
            **kwargs,
    ):
        super().__init__("MoeTokenUnpermute", CoreType.AIV, input_precision, output_precision)
        self.input_dtypes = input_dtypes or [input_precision, DType.INT32, input_precision]
        self.output_shape = output_shape

    @staticmethod
    def _compute_unit_h_space(input_size: int, buffer_num: int) -> int:
        cast_num = 0 if input_size == FLOAT_DATA_SIZE else CAST_NUM
        return input_size * (QUE_NUM + buffer_num - 1) + FLOAT_DATA_SIZE * cast_num

    def _compute_tiling(self, shapes: list, aicore: AICoreCostModel, tiling_param: TilingParam):
        permuted_tokens, sorted_indices = shapes[0], shapes[1]
        probs = shapes[2] if len(shapes) > 2 and shapes[2] else None
        hidden = int(permuted_tokens[1])
        total_length = int(sorted_indices[0])
        have_probs = probs is not None
        top_k = int(probs[1]) if have_probs else max(1, int(tiling_param.n1 or 1))
        tokens_num = int(probs[0]) if have_probs else _safe_div(total_length, top_k)
        num_out_tokens = int(permuted_tokens[0])
        input_size = self.input_precision.size
        index_size = self.input_dtypes[1].size if len(self.input_dtypes) > 1 else DType.INT32.size
        prob_dtype = self.input_dtypes[2] if len(self.input_dtypes) > 2 else self.input_precision
        prob_size = prob_dtype.size
        core_num = min(tokens_num, tiling_param.core_num)
        ub_size = int(aicore.arc_config.local_mem[MemLoc.UB])

        max_hidden = _safe_div(
            ub_size - RESERVE_SPACE,
            self._compute_unit_h_space(input_size, MIN_BUFFER_NUM),
        )
        max_hidden = _align_n(max_hidden - ALIGN_512, ALIGN_512)
        if _align_n(hidden, ALIGN_512) <= max_hidden:
            hidden_len, hidden_num, hidden_remain = hidden, 1, 0
        else:
            hidden_len = max_hidden
            hidden_num = _safe_div(hidden, max_hidden)
            hidden_remain = hidden % max_hidden

        buffer_num = MAX_BUFFER_NUM
        while buffer_num > MIN_BUFFER_NUM and hidden_len > _safe_div(
                ub_size - RESERVE_SPACE,
                self._compute_unit_h_space(input_size, buffer_num),
        ):
            buffer_num -= 1

        remain_ub = ub_size - _align_n(hidden_len, ALIGN_512) * self._compute_unit_h_space(input_size, buffer_num)
        remain_ub -= ALIGN_256

        token_per_core = _safe_div(tokens_num, core_num)
        token_core_remain = tokens_num % core_num
        unit_token_space = index_size
        if have_probs:
            unit_token_space += prob_size
            if prob_size != FLOAT_DATA_SIZE:
                unit_token_space += FLOAT_DATA_SIZE
        if remain_ub >= token_per_core * top_k * unit_token_space:
            token_len, token_num, token_remain = token_per_core, 1, 0
        else:
            token_len = max(1, _safe_div(remain_ub, top_k * unit_token_space))
            token_num = _safe_div(token_per_core, token_len)
            token_remain = token_per_core % token_len

        return {
            "hidden": hidden,
            "total_length": total_length,
            "have_probs": have_probs,
            "top_k": top_k,
            "tokens_num": tokens_num,
            "num_out_tokens": num_out_tokens,
            "hidden_len": hidden_len,
            "hidden_num": hidden_num,
            "hidden_remain": hidden_remain,
            "token_per_core": token_per_core,
            "token_core_remain": token_core_remain,
            "token_len": token_len,
            "token_num": token_num,
            "token_remain": token_remain,
            "used_core_num": core_num,
            "prob_dtype": prob_dtype,
            "buffer_num": buffer_num,
        }

    def get_tiling_strategy(self, shapes: list) -> list[TilingParam]:
        probs = shapes[2] if len(shapes) > 2 and shapes[2] else None
        top_k = int(probs[1]) if probs else 1
        tokens = int(probs[0]) if probs else max(1, int(shapes[1][0]) // top_k)
        return [TilingParam(0, 0, 0, 1, top_k, 0, 0, min(tokens, 1), 1, swizzle_offset=0, swizzle_direction=0)]

    def _vec(self, aicore: AICoreCostModel, op_type: VecOpType, elements: int, precision: DType):
        src = TensorData("src", precision, ["n"], MemLoc.UB)
        dst = TensorData("dst", precision, ["n"], MemLoc.UB)
        op = VectorBasicOp(op_type, [src], [dst])
        return aicore.time_vec([op], {op.id: max(1, elements)})

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        t = self._compute_tiling(shapes, aicore, tiling_param[0])
        group_tokens = [t["token_len"]] * t["token_num"]
        critical_remain = t["token_remain"] + (1 if t["token_core_remain"] > 0 else 0)
        if critical_remain > 0:
            group_tokens.append(critical_remain)

        mte2 = 0.0
        mte3 = 0.0
        vec = 0.0
        cycles = 0.0
        core_time = 0.0

        for tokens in group_tokens:
            index_bytes = tokens * t["top_k"] * self.input_dtypes[1].size
            # CalMultiOutToken loads one contiguous indices/probs group before
            # entering the compiler-pipelined output-token loop.
            group_mte2 = aicore.time_mte2_aiv(
                [index_bytes], 1, t["used_core_num"], False
            )
            prologue_vec = prologue_cycles = 0.0
            if t["have_probs"]:
                prob_bytes = tokens * t["top_k"] * t["prob_dtype"].size
                group_mte2 += aicore.time_mte2_aiv(
                    [prob_bytes], 1, t["used_core_num"], False
                )
                if t["prob_dtype"] != DType.FP32:
                    precision = DType.FP16 if t["prob_dtype"] == DType.BF16 else t["prob_dtype"]
                    prologue_vec, prologue_cycles = self._vec(
                        aicore, VecOpType.CONV_BF162F32, tokens * t["top_k"], precision
                    )

            token_mte2 = aicore.time_mte2_aiv(
                [tokens * t["top_k"] * t["hidden"] * self.input_precision.size],
                1,
                t["used_core_num"],
                False,
            )
            out_mte3 = aicore.time_mte3(
                [tokens * t["hidden"] * self.output_precision.size],
                0,
                t["used_core_num"],
                False,
            )
            body_vec = body_cycles = 0.0
            if self.input_precision != DType.FP32:
                value, cycle = self._vec(
                    aicore, VecOpType.CONV_BF162F32,
                    tokens * t["top_k"] * t["hidden"],
                    DType.FP16 if self.input_precision == DType.BF16 else self.input_precision,
                )
                body_vec += value
                body_cycles += cycle
                value, cycle = self._vec(
                    aicore, VecOpType.CONV_F322BF16, tokens * t["hidden"], DType.FP32
                )
                body_vec += value
                body_cycles += cycle
            if t["have_probs"]:
                value, cycle = self._vec(
                    aicore, VecOpType.VMULS, tokens * t["top_k"] * t["hidden"], DType.FP32
                )
                body_vec += value
                body_cycles += cycle
            if t["top_k"] > 1:
                value, cycle = self._vec(
                    aicore, VecOpType.VADD, tokens * (t["top_k"] - 1) * t["hidden"], DType.FP32
                )
                body_vec += value
                body_cycles += cycle

            mte2 += group_mte2 + token_mte2
            mte3 += out_mte3
            vec += prologue_vec + body_vec
            cycles += prologue_cycles + body_cycles
            # The output-token loop is compiled under bisheng auto_sync
            # parallel and uses a multi-buffer tokens queue. Keep VEC work in
            # the component report; the queued MTE2/MTE3 path is the observed
            # critical stage represented by classic ENG.
            core_time += group_mte2 + prologue_vec + max(token_mte2, out_mte3)

        result = _result(mte2, vec, mte3, cycles)
        result[ResultKey.CORE_TIME] = core_time
        result[ResultKey.AIV_TIME] = core_time
        return result
