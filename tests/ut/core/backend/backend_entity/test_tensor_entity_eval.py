# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
TensorEntity.eval() 负数索引/切片解析的后端测试

测试内容：
1. 正数切片的 eval（回归验证）
2. 负数索引的 eval（offset 解析）
3. 负数切片的 eval（offset 和 shape 解析）
4. inf（裸冒号）的 eval
5. 混合场景
6. 边界条件
"""

import math
import pytest

from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.backend_entity.backend_context import EvalCtxEntity
from core.backend.backend_entity.backend_math import (
    ConstExprEntity, VarExprEntity, BinaryExprEntity, ExprOpEnum
)
from core.common.entity import DType, MemLoc


# 辅助：模拟前端产生 inf shape 的 BinaryExprEntity
# 前端 RangeIR(0, inf, 1).get_shape() → OpExprIR(SUB, ConstExprIR(inf), ConstExprIR(0))
def _inf_shape():
    return BinaryExprEntity(ExprOpEnum.SUB, ConstExprEntity(math.inf), ConstExprEntity(0))


def _make_ctx(**kwargs):
    """创建简单的 EvalCtxEntity"""
    return EvalCtxEntity(env=kwargs)


# ==========================================================
# 一、正数切片 eval（回归验证）
# ==========================================================

class TestEvalPositiveSlice:
    """测试正数切片的 eval，确保不回归"""

    def test_positive_range(self):
        """A[1:5] 在 [128] 上 → shape=[4], offset=[1]"""
        raw_shape = [128]
        tensor = TensorEntity(
            name='X', shape=[4], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[1]
        )
        result = tensor.eval(_make_ctx())
        assert result.shape == [4]
        assert result.offset == [1]

    def test_full_range(self):
        """A[:] 在 [128, 64] 上 → shape=[128, 64], offset=[0, 0]"""
        raw_shape = [128, 64]
        tensor = TensorEntity(
            name='X', shape=[128, 64], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[0, 0]
        )
        result = tensor.eval(_make_ctx())
        assert result.shape == [128, 64]
        assert result.offset == [0, 0]

    def test_shape_capped_by_raw_dim(self):
        """shape 超过 raw_dim - offset 时应被截断"""
        raw_shape = [10]
        tensor = TensorEntity(
            name='X', shape=[100], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[3]
        )
        result = tensor.eval(_make_ctx())
        # min(100, 10-3) = 7
        assert result.shape == [7]
        assert result.offset == [3]


# ==========================================================
# 二、负数索引 eval
# ==========================================================

class TestEvalNegativeOffset:
    """测试负数偏移的解析"""

    def test_negative_offset_single(self):
        """A[-1] 在 [128] 上 → offset 解析为 127, shape=1"""
        raw_shape = [128]
        tensor = TensorEntity(
            name='X', shape=[1], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[-1]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [127]
        assert result.shape == [1]

    def test_negative_offset_multi_dim(self):
        """A[-3:-1, 0:5] 在 [128, 64] 上 → offset=[125, 0], shape=[2, 5]"""
        raw_shape = [128, 64]
        tensor = TensorEntity(
            name='X', shape=[2, 5], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[-3, 0]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [125, 0]
        assert result.shape == [2, 5]

    def test_negative_offset_last_element(self):
        """A[-1, -1] 在 [128, 64] 上 → offset=[127, 63], shape=[1, 1]"""
        raw_shape = [128, 64]
        tensor = TensorEntity(
            name='X', shape=[1, 1], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[-1, -1]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [127, 63]
        assert result.shape == [1, 1]

    def test_negative_offset_first_element(self):
        """A[-128] 在 [128] 上 → offset 解析为 0"""
        raw_shape = [128]
        tensor = TensorEntity(
            name='X', shape=[1], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[-128]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [0]
        assert result.shape == [1]


# ==========================================================
# 三、负数切片 eval
# ==========================================================

class TestEvalNegativeSlice:
    """测试负数切片的 shape 解析"""

    def test_negative_start_negative_end(self):
        """A[-5:-2] 在 [128] 上 → offset=123, shape=3"""
        raw_shape = [128]
        # start=-5, end=-2, shape=end-start=(-2)-(-5)=3
        tensor = TensorEntity(
            name='X', shape=[3], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[-5]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [123]
        assert result.shape == [3]

    def test_negative_end_only(self):
        """A[:-2] 在 [128] 上 → offset=0, shape=126

        注意：前端产生的 shape 为 -2 (end=-2, start=0)
        eval 应将其解析为 128 + (-2) = 126
        """
        raw_shape = [128]
        tensor = TensorEntity(
            name='X', shape=[-2], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[0]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [0]
        assert result.shape == [126]

    def test_negative_start_to_end(self):
        """A[-5:] 在 [128] 上 → offset=123, shape=5

        前端产生 end=inf, shape=inf-(-5)=inf
        eval: min(inf, 128-123) = 5
        """
        raw_shape = [128]
        # shape = inf - (-5) = inf (通过 ExprEntity 表达)
        inf_from_neg = BinaryExprEntity(
            ExprOpEnum.SUB, ConstExprEntity(math.inf), ConstExprEntity(-5)
        )
        tensor = TensorEntity(
            name='X', shape=[inf_from_neg], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[ConstExprEntity(-5)]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [123]
        assert result.shape == [5]


# ==========================================================
# 四、inf（裸冒号）eval
# ==========================================================

class TestEvalInfSlice:
    """测试 inf（裸冒号产生的 shape）的 eval"""

    def test_inf_shape_capped(self):
        """A[:] 在 [128, 64] 上 → inf 被 min 截断为 raw_dim"""
        raw_shape = [128, 64]
        tensor = TensorEntity(
            name='X', shape=[_inf_shape(), _inf_shape()], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[ConstExprEntity(0), ConstExprEntity(0)]
        )
        result = tensor.eval(_make_ctx())
        assert result.shape == [128, 64]

    def test_inf_shape_with_offset(self):
        """A[3:] 在 [128] 上 → inf 被截断为 128-3=125"""
        raw_shape = [128]
        tensor = TensorEntity(
            name='X', shape=[_inf_shape()], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[ConstExprEntity(3)]
        )
        result = tensor.eval(_make_ctx())
        assert result.shape == [125]
        assert result.offset == [3]


# ==========================================================
# 五、ExprEntity shape/offset eval
# ==========================================================

class TestEvalExprEntity:
    """测试 shape/offset 为 ExprEntity（非 int）时的 eval"""

    def test_binary_expr_shape(self):
        """整数索引产生的 BinaryExprEntity shape 应被正确 eval"""
        raw_shape = [128]
        # 模拟 A[5] 的 shape: end - start = (5+1) - 5 = 1
        shape_expr = BinaryExprEntity(
            ExprOpEnum.SUB,
            BinaryExprEntity(ExprOpEnum.ADD, ConstExprEntity(5), ConstExprEntity(1)),
            ConstExprEntity(5)
        )
        tensor = TensorEntity(
            name='X', shape=[shape_expr], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[ConstExprEntity(5)]
        )
        result = tensor.eval(_make_ctx())
        assert result.shape == [1]
        assert result.offset == [5]

    def test_variable_expr_shape(self):
        """变量表达式 shape 应在提供上下文时正确 eval"""
        raw_shape = [128]
        # 模拟 A[i:i+n] 的 shape: (i+n) - i = n
        shape_expr = BinaryExprEntity(
            ExprOpEnum.SUB,
            BinaryExprEntity(ExprOpEnum.ADD, VarExprEntity('i'), VarExprEntity('n')),
            VarExprEntity('i')
        )
        tensor = TensorEntity(
            name='X', shape=[shape_expr], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[VarExprEntity('i')]
        )
        result = tensor.eval(_make_ctx(i=10, n=32))
        assert result.shape == [32]
        assert result.offset == [10]


# ==========================================================
# 六、边界条件
# ==========================================================

class TestEvalEdgeCases:
    """测试边界条件"""

    def test_no_raw_tensor(self):
        """没有 raw_tensor 的张量 eval 不应修改 shape/offset"""
        tensor = TensorEntity(
            name='A', shape=[128, 64], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name=None, raw_shape=None, offset=None
        )
        result = tensor.eval(_make_ctx())
        assert result.shape == [128, 64]
        assert result.offset is None

    def test_zero_offset(self):
        """offset=0 的张量 eval 不受影响"""
        raw_shape = [128]
        tensor = TensorEntity(
            name='X', shape=[128], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[0]
        )
        result = tensor.eval(_make_ctx())
        assert result.offset == [0]
        assert result.shape == [128]

    def test_get_size_after_eval(self):
        """eval 之后 get_size 应返回正确字节数"""
        raw_shape = [128]
        tensor = TensorEntity(
            name='X', shape=[_inf_shape()], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[ConstExprEntity(0)]
        )
        result = tensor.eval(_make_ctx())
        # shape = [128], FP32 = 4 bytes, size = 128 * 4 = 512
        assert result.get_size() == 512

    def test_overlaps_with_after_eval(self):
        """eval 之后 overlaps_with 应正确判断重叠"""
        raw_shape = [128]
        t1 = TensorEntity(
            name='X1', shape=[_inf_shape()], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[ConstExprEntity(0)]
        ).eval(_make_ctx())
        t2 = TensorEntity(
            name='X2', shape=[10], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[5]
        ).eval(_make_ctx())
        # t1: [0, 128), t2: [5, 15) → 重叠
        assert t1.overlaps_with(t2)

    def test_no_overlap_after_eval(self):
        """eval 之后不重叠的张量应正确判断"""
        raw_shape = [128]
        t1 = TensorEntity(
            name='X1', shape=[10], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[0]
        ).eval(_make_ctx())
        t2 = TensorEntity(
            name='X2', shape=[10], dtype=DType.FP32, mem_loc=MemLoc.GM,
            raw_name='A', raw_shape=raw_shape, offset=[20]
        ).eval(_make_ctx())
        # t1: [0, 10), t2: [20, 30) → 不重叠
        assert not t1.overlaps_with(t2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
