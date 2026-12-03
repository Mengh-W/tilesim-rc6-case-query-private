# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

ROW, COL, TOP_K, input_ids_dtype, tid2eid_dtype = T.define_symbol(5)

# DeepSeek V4 MoeGatingTopKHash hash 分支理论极限 DSL（移植自 master）。
# 主路径: sqrt(log(exp(x)+1)) -> tid2eid[key,:k] gather -> reduce_sum -> div。
# 限制: +1/+eps/routed_scaling 立即数不建模（master 同款）；gather 以
# view 取前 TOP_K 列表达 [ROW,TOP_K] 访问量（VCOPY 开销由 reduce 输入计）。


@T.prim_func
def moe_gating_topk_hash(x: T.Tensor((ROW, COL), DType.FP32),
                         input_ids: T.Tensor((ROW,), input_ids_dtype),
                         tid2eid_access: T.Tensor((ROW, TOP_K), tid2eid_dtype),
                         y: T.Tensor((ROW, TOP_K), DType.FP32),
                         expert_idx: T.Tensor((ROW, TOP_K), DType.INT32)):
    # input_ids 的逐行标量读取（view 引用触发 GM→UB 搬运记账，master 用 null_op）
    ids_ub = T.compute.view(input_ids, shape=(ROW,), dtype=input_ids_dtype)

    exp_fp32 = T.compute.exp(x)
    log_fp32 = T.compute.log(exp_fp32)
    norm_fp32 = T.compute.sqrt(log_fp32)

    selected = T.compute.view(norm_fp32, shape=(ROW, TOP_K), dtype=DType.FP32)
    selected_sum = T.compute.reduce_sum(selected, axis=1, shape=(ROW, 1), dtype=DType.FP32)
    selected_sum_bc = T.compute.broadcast(selected_sum, axis=1, shape=(ROW, TOP_K), dtype=DType.FP32)
    y_ub = T.compute.div(selected, selected_sum_bc)
    T.copy(y_ub, y)

    expert_idx_ub = T.compute.view(tid2eid_access, shape=(ROW, TOP_K), dtype=tid2eid_dtype)
    T.copy(expert_idx_ub, expert_idx)
