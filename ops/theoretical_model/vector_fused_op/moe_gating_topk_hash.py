# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.common.backend_config import BackendConfig, FitParamKey
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype = T.define_symbol(3)


# ============================================================================
# vllm-ascend 源码参考 (repo: vllm-project/vllm-ascend, branch: main)
#
# 算子定义 (op_def):
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_def.cpp
# Tiling 实现:
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_tiling.h
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_tiling.cpp
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_tiling_arch35.h
# Kernel 实现:
#   csrc/moe/moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash.cpp (入口)
#   csrc/moe/moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash_regbase.h (A3/950 主实现)
#   csrc/moe/moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash_e_k_fullload.h (全量加载)
#   csrc/moe/moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash_generalized.h (通用分组)
#   csrc/moe/moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash_without_group.h (无分组)
#   csrc/moe/moe_gating_top_k_hash/op_kernel/common.h
#   csrc/moe/moe_gating_top_k_hash/op_kernel/common_regbase.h
# Python 调用方:
#   vllm_ascend/ops/fused_moe.py (MoeLayer 中调用)
#
# 算子功能:
#   MoE 门控 TopK 选择 + Hash 路由，用于 DeepSeek V4 MoE 层。
#   输入 x [num_tokens, num_experts] 经 Sigmoid 归一化后做 TopK 选择，
#   通过 input_ids 和 tid2eid 进行 Hash 路由，输出 TopK 值、专家索引和归一化结果。
#
# 输入:
#   x:         [num_tokens, num_experts] FP32/FP16/BF16 - 门控 logits
#   bias:      [num_experts] (可选) - 偏置
#   input_ids: [num_tokens] INT64/INT32 - hash 路由输入 ID
#   tid2eid:   [hash_table_size, k] INT32/INT64 - token 到 expert 映射表
# 输出:
#   y:          [num_tokens, k] - TopK 值
#   expert_idx: [num_tokens, k] INT32 - 专家索引
#   out:        [num_tokens, k] FP32 - 归一化输出
# 属性:
#   k:                     Top-K 选择数 (必填)
#   k_group:               分组路由组数 (默认 1)
#   group_count:           组数量 (默认 1)
#   renorm:                重归一化模式 (默认 0)
#   routed_scaling_factor: 路由缩放因子 (默认 1.0)
# ============================================================================


def moe_gating_topk_hash(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
):
    """MoeGatingTopKHash 理论极限 DSL 实现（近似）

    实际 kernel 包含: Sigmoid 归一化 + TopK 排序选择 + Hash 路由查找 + 重归一化。
    此处通过 exp + mul + max + min 等操作近似建模整体计算量。
    Hash 路由的数据搬入开销通过拟合系数补偿。
    """
    sig = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    tmp1 = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    tmp2 = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)

    # Sigmoid 归一化近似: exp(x) + 额外乘法模拟加法和除法开销
    T.TensorOp.exp(sig, x)
    T.TensorOp.mul(sig, sig, sig)

    # TopK 排序选择近似: mul + max + min 模拟排序和选择计算量
    T.TensorOp.mul(tmp1, sig, sig)
    T.TensorOp.max(tmp2, tmp1, sig)
    T.TensorOp.min(tmp1, tmp2, sig)

    # 重归一化近似
    T.TensorOp.mul(output_ub, tmp1, sig)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.MoeGatingTopKHash, BackendType.THEO)
class TheoMoeGatingTopKHash(TheoreticalOperator):
    """MoeGatingTopKHash 理论极限模型

    Profiling 参数示例:
      x:         [32768, 256] FP32
      bias:      未提供 (可选)
      input_ids: [32768] INT64
      tid2eid:   [129280, 6] INT32
    推断: num_tokens=32768, num_experts=256, k=6
    """

    operator_dsl = moe_gating_topk_hash

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['num_tokens', 'num_experts', 'input_dtype']
            missing = [k for k in required_keys if k not in input_dict]
            if missing:
                raise ValueError(
                    f"[TheoOp.{TheoMoeGatingTopKHash.op_name}]: missing keys: {missing}"
                )
        else:
            input_shapes = self.op_input.input_shapes
            output_shapes = self.op_input.output_shapes
            if len(input_shapes) < 1:
                raise ValueError(
                    f"[TheoOp.{TheoMoeGatingTopKHash.op_name}]: inputs len must be >= 1"
                )
            if len(output_shapes) < 1:
                raise ValueError(
                    f"[TheoOp.{TheoMoeGatingTopKHash.op_name}]: outputs len must be >= 1"
                )
            # x 至少是 2 维: [num_tokens, num_experts]
            if len(input_shapes[0]) < 2:
                raise ValueError(
                    f"[TheoOp.{TheoMoeGatingTopKHash.op_name}]: x must be at least 2D"
                )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            num_tokens = int(input_dict['num_tokens'])
            num_experts = int(input_dict['num_experts'])
            d_type = DType.from_str(input_dict['input_dtype'])
        else:
            input_shapes = self.op_input.input_shapes
            # x: [num_tokens, num_experts]
            x_shape = input_shapes[0]
            num_tokens = x_shape[0]
            num_experts = x_shape[1] if len(x_shape) > 1 else 1
            d_type = self.op_input.input_dtypes[0]

        return {
            'ROW': num_tokens,
            'COL': num_experts,
            'dtype': d_type,
        }

    def _adjust_coeff(self, backend_config: BackendConfig):
        """拟合系数设置

        实际 kernel 中包含 DSL 未显式建模的操作:
        - Sigmoid 的 add 和 div 操作
        - TopK 排序的 bitsort 操作
        - Hash 路由的 input_ids 和 tid2eid 数据搬入 (MTE2)
        - 3 个输出的搬出 (MTE3): y, expert_idx, out (均为 [num_tokens, k])
        - Cast 操作 (若输入非 FP32)

        通过 COMP_COEFF 和 BW_COEFF 进行整体拟合。
        """
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 0.5

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 0.8

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 5.0
