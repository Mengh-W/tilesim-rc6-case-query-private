# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import math
from typing import Any

from core.common.entity import DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.compressor.a2a3.dsl import compressor_eng, compressor_eng_vllm


@op_registry.register(OpType.Compressor, BackendType.ENG)
class EngCompressor(EngineeringOperator):
    """Engineering DSL model for the Compressor MIX kernel (MM1 + softmax + RMSNorm/Rope)."""

    @property
    def operator_dsl(self):
        if len(self.op_input.input_shapes) == 12:
            return compressor_eng_vllm
        return compressor_eng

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
