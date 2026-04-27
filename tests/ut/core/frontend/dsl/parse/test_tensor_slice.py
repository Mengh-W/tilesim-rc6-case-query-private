# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
张量切片解析的单元测试

测试内容：
1. subscript_dim_parse - 单维度下标解析
2. _tensor_parse_by_view_range - 完整张量切片解析
"""

import ast
import math
import pytest

from core.common.entity import DType, MemLoc
from core.frontend.dsl.parse.dsl_to_expr_ir import subscript_dim_parse, slice_parse
from core.frontend.dsl.parse.dsl_to_tensor_ir import _tensor_parse_by_view_range
from core.frontend.dsl.parse.ssa_env import SSAEnv
from core.frontend.ir.core.ir_entity import TensorIR
from core.frontend.ir.core.ir_math import RangeIR, ConstExprIR, VarExprIR, OpExprIR


# ---------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------

def _parse_subscript_single(code):
    """解析单维度下标表达式，返回 AST 节点
    例如: _parse_subscript_single('A[0]') 返回 Constant(0)
          _parse_subscript_single('A[1:3]') 返回 Slice(1,3)
    """
    node = ast.parse(code, mode='eval').body  # ast.Subscript
    return node.slice


def _parse_subscript(code):
    """解析完整下标表达式，返回 ast.Subscript 节点"""
    return ast.parse(code, mode='eval').body


def _make_3d_tensor_env(name='A', shape=None):
    """创建含有一个3D张量的 SSAEnv，用于切片测试"""
    env = SSAEnv()
    if shape is None:
        shape = [ConstExprIR(128), ConstExprIR(64), ConstExprIR(32)]
    tensor = TensorIR(name=name, shape=shape, dtype=DType.FP32, mem_loc=MemLoc.GM)
    env.write_var(tensor)
    return env


def _make_2d_tensor_env(name='A', shape=None):
    """创建含有一个2D张量的 SSAEnv"""
    env = SSAEnv()
    if shape is None:
        shape = [ConstExprIR(64), ConstExprIR(32)]
    tensor = TensorIR(name=name, shape=shape, dtype=DType.FP32, mem_loc=MemLoc.GM)
    env.write_var(tensor)
    return env


# ==========================================================
# 一、subscript_dim_parse 单维度下标解析测试
# ==========================================================

class TestSubscriptDimParseBasicSlice:
    """测试标准切片解析"""

    def test_basic_slice(self):
        """A[1:3] → RangeIR(1, 3, 1)"""
        dim = _parse_subscript_single('A[1:3]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 1
        assert result.end.value == 3
        assert result.step.value == 1

    def test_slice_start_only(self):
        """A[5:] → RangeIR(5, inf, 1)"""
        dim = _parse_subscript_single('A[5:]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 5
        assert result.end.value == math.inf
        assert result.step.value == 1

    def test_slice_end_only(self):
        """A[:10] → RangeIR(0, 10, 1)"""
        dim = _parse_subscript_single('A[:10]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 0
        assert result.end.value == 10
        assert result.step.value == 1

    def test_slice_bare_colon(self):
        """A[:] → RangeIR(0, inf, 1)"""
        dim = _parse_subscript_single('A[:]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 0
        assert result.end.value == math.inf
        assert result.step.value == 1

    def test_slice_with_step(self):
        """A[::2] → RangeIR(0, inf, 2)"""
        dim = _parse_subscript_single('A[::2]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 0
        assert result.end.value == math.inf
        assert result.step.value == 2

    def test_slice_full(self):
        """A[1:10:3] → RangeIR(1, 10, 3)"""
        dim = _parse_subscript_single('A[1:10:3]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 1
        assert result.end.value == 10
        assert result.step.value == 3

    def test_slice_variable_bounds(self):
        """A[i:j] → RangeIR(VarExprIR('i'), VarExprIR('j'), 1)"""
        dim = _parse_subscript_single('A[i:j]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert isinstance(result.start, VarExprIR) and result.start.name == 'i'
        assert isinstance(result.end, VarExprIR) and result.end.name == 'j'
        assert result.step.value == 1


class TestSubscriptDimParseIntegerIndex:
    """测试整数索引"""

    def test_integer_zero(self):
        """A[0] → RangeIR(0, 0+1, 1)"""
        dim = _parse_subscript_single('A[0]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 0
        assert isinstance(result.end, OpExprIR)  # 0 + 1
        assert result.step.value == 1

    def test_integer_positive(self):
        """A[5] → RangeIR(5, 5+1, 1)"""
        dim = _parse_subscript_single('A[5]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 5
        assert isinstance(result.end, OpExprIR)
        assert result.step.value == 1

    def test_variable_index(self):
        """A[i] → RangeIR(VarExprIR('i'), i+1, 1)"""
        dim = _parse_subscript_single('A[i]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert isinstance(result.start, VarExprIR) and result.start.name == 'i'
        assert isinstance(result.end, OpExprIR)
        assert result.step.value == 1

    def test_expression_index(self):
        """A[i+1] → RangeIR(i+1, (i+1)+1, 1)"""
        dim = _parse_subscript_single('A[i+1]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert isinstance(result.start, OpExprIR)  # i+1
        assert isinstance(result.end, OpExprIR)     # (i+1)+1
        assert result.step.value == 1


class TestSubscriptDimParseNegativeIndex:
    """测试负数索引"""

    def test_negative_constant(self):
        """A[-1] → RangeIR(-1, 0, 1)"""
        dim = _parse_subscript_single('A[-1]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == -1
        assert isinstance(result.end, OpExprIR)  # -1+1=0
        assert result.step.value == 1

    def test_negative_variable(self):
        """A[-k] → RangeIR(0-k, (0-k)+1, 1)"""
        dim = _parse_subscript_single('A[-k]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert isinstance(result.start, OpExprIR)  # 0 - k
        assert isinstance(result.end, OpExprIR)
        assert result.step.value == 1


class TestSubscriptDimParseNegativeSlice:
    """测试负数切片"""

    def test_negative_start_end(self):
        """A[-3:-1] → RangeIR(-3, -1, 1)"""
        dim = _parse_subscript_single('A[-3:-1]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == -3
        assert result.end.value == -1
        assert result.step.value == 1

    def test_negative_start_only(self):
        """A[-5:] → RangeIR(-5, inf, 1)"""
        dim = _parse_subscript_single('A[-5:]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == -5
        assert result.end.value == math.inf
        assert result.step.value == 1

    def test_negative_end_only(self):
        """A[:-2] → RangeIR(0, -2, 1)"""
        dim = _parse_subscript_single('A[:-2]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 0
        assert result.end.value == -2
        assert result.step.value == 1

    def test_negative_step(self):
        """A[::-1] → RangeIR(0, inf, -1)"""
        dim = _parse_subscript_single('A[::-1]')
        result = subscript_dim_parse(dim)
        assert isinstance(result, RangeIR)
        assert result.start.value == 0
        assert result.end.value == math.inf
        assert result.step.value == -1


# ==========================================================
# 二、_tensor_parse_by_view_range 完整张量切片解析测试
# ==========================================================

class TestViewRangeBasicSlice:
    """测试基本切片（已有功能不应回归）"""

    def test_multi_dim_slice(self):
        """A[1:3, 2:5, 0:10] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[1:3, 2:5, 0:10]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        # dim 0: [1:3]
        assert result.shape[0].start.value == 1
        assert result.shape[0].end.value == 3
        # dim 1: [2:5]
        assert result.shape[1].start.value == 2
        assert result.shape[1].end.value == 5
        # dim 2: [0:10]
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == 10

    def test_all_colons(self):
        """A[:, :, :] 在3D张量上 → 所有维度全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[:, :, :]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        for dim in result.shape:
            assert dim.start.value == 0
            assert dim.end.value == math.inf
            assert dim.step.value == 1

    def test_dtype_and_mem_loc_preserved(self):
        """切片应保留原始张量的 dtype 和 mem_loc"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[0:10, 0:10, 0:10]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert result.dtype == DType.FP32
        assert result.mem_loc == MemLoc.GM
        assert result.raw_tensor is not None

    def test_variable_slice(self):
        """A[i:i+n, j:j+m, :] 使用变量切片"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[i:i+n, j:j+m, :]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert isinstance(result.shape[0].start, VarExprIR)
        assert result.shape[0].start.name == 'i'
        assert isinstance(result.shape[2].start, ConstExprIR)
        assert result.shape[2].start.value == 0


class TestViewRangeSingleSubscript:
    """测试单下标（非Tuple）"""

    def test_single_integer_on_3d(self):
        """A[0] 在3D张量上 → 补充尾部为全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[0]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        # dim 0: [0:1]
        assert result.shape[0].start.value == 0
        # dim 1, 2: 全范围
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == math.inf

    def test_single_slice_on_3d(self):
        """A[1:3] 在3D张量上 → 补充尾部为全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[1:3]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert result.shape[0].start.value == 1
        assert result.shape[0].end.value == 3
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf

    def test_single_bare_colon_on_3d(self):
        """A[:] 在3D张量上 → 补充尾部为全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[:]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        for dim in result.shape:
            assert dim.start.value == 0
            assert dim.end.value == math.inf

    def test_single_integer_on_1d(self):
        """A[3] 在1D张量上 → 只有一个维度"""
        env = SSAEnv()
        tensor = TensorIR(name='A', shape=[ConstExprIR(100)], dtype=DType.FP32, mem_loc=MemLoc.GM)
        env.write_var(tensor)
        node = _parse_subscript('A[3]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 1
        assert result.shape[0].start.value == 3


class TestViewRangeImplicitTrailingColon:
    """测试隐式尾部冒号（缺少的维度自动补充 :）"""

    def test_two_indices_on_3d(self):
        """A[:, :] 在3D张量上 → 自动补充第3维"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[:, :]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == math.inf

    def test_one_slice_on_2d(self):
        """A[:] 在2D张量上 → 自动补充第2维"""
        env = _make_2d_tensor_env()
        node = _parse_subscript('A[:]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 2
        assert result.shape[0].start.value == 0
        assert result.shape[0].end.value == math.inf
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf


class TestViewRangeEllipsis:
    """测试省略号（...）"""

    def test_ellipsis_at_start(self):
        """A[..., 0:3] 在3D张量上 → 前两维全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[..., 0:3]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        # 前两维为全范围
        assert result.shape[0].start.value == 0
        assert result.shape[0].end.value == math.inf
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf
        # 最后一维为 0:3
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == 3

    def test_ellipsis_at_end(self):
        """A[0, ...] 在3D张量上 → 后两维全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[0, ...]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        # 第一维为整数索引
        assert result.shape[0].start.value == 0
        # 后两维为全范围
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == math.inf

    def test_ellipsis_in_middle(self):
        """A[0, ..., 0:3] 在3D张量上 → 中间一维全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[0, ..., 0:3]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        # 第一维：整数索引
        assert result.shape[0].start.value == 0
        # 中间维：全范围
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf
        # 最后一维：0:3
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == 3

    def test_ellipsis_only(self):
        """A[...] 在3D张量上 → 所有维度全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[...]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        for dim in result.shape:
            assert dim.start.value == 0
            assert dim.end.value == math.inf
            assert dim.step.value == 1

    def test_ellipsis_with_slice(self):
        """A[..., 1:10] 在3D张量上 → 前两维全范围，最后一维 1:10"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[..., 1:10]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert result.shape[0].start.value == 0
        assert result.shape[0].end.value == math.inf
        assert result.shape[2].start.value == 1
        assert result.shape[2].end.value == 10

    def test_ellipsis_on_2d(self):
        """A[..., 0:3] 在2D张量上 → 第一维全范围"""
        env = _make_2d_tensor_env()
        node = _parse_subscript('A[..., 0:3]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 2
        assert result.shape[0].start.value == 0
        assert result.shape[0].end.value == math.inf
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == 3


class TestViewRangeMixedIndex:
    """测试混合索引（整数 + 切片）"""

    def test_int_then_slice(self):
        """A[0, 1:3] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[0, 1:3]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        # dim 0: 整数索引 [0:1]
        assert result.shape[0].start.value == 0
        # dim 1: 切片 [1:3]
        assert result.shape[1].start.value == 1
        assert result.shape[1].end.value == 3
        # dim 2: 隐式全范围
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == math.inf

    def test_slice_then_int(self):
        """A[1:3, 0] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[1:3, 0]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert result.shape[0].start.value == 1
        assert result.shape[0].end.value == 3
        assert result.shape[1].start.value == 0
        assert result.shape[2].start.value == 0
        assert result.shape[2].end.value == math.inf

    def test_int_slice_int(self):
        """A[0, 1:3, 2] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[0, 1:3, 2]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert result.shape[0].start.value == 0
        assert result.shape[1].start.value == 1
        assert result.shape[1].end.value == 3
        assert result.shape[2].start.value == 2

    def test_variable_mixed(self):
        """A[i, j:j+n] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[i, j:j+n]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert isinstance(result.shape[0].start, VarExprIR)
        assert result.shape[0].start.name == 'i'
        assert isinstance(result.shape[1].start, VarExprIR)
        assert result.shape[1].start.name == 'j'


class TestViewRangeNegativeIndex:
    """测试负数索引在完整切片中的使用"""

    def test_single_negative_on_3d(self):
        """A[-1] 在3D张量上 → [-1:0] + 尾部全范围"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[-1]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert result.shape[0].start.value == -1
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf

    def test_negative_slice(self):
        """A[-3:-1, :, :] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[-3:-1, :, :]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert result.shape[0].start.value == -3
        assert result.shape[0].end.value == -1
        assert result.shape[1].start.value == 0
        assert result.shape[1].end.value == math.inf

    def test_mixed_negative_and_positive(self):
        """A[-5, 1:3] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[-5, 1:3]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert len(result.shape) == 3
        assert result.shape[0].start.value == -5
        assert result.shape[1].start.value == 1
        assert result.shape[1].end.value == 3


class TestViewRangeStep:
    """测试步长切片"""

    def test_step_in_first_dim(self):
        """A[::2, :, :] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[::2, :, :]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert result.shape[0].start.value == 0
        assert result.shape[0].end.value == math.inf
        assert result.shape[0].step.value == 2
        assert result.shape[1].step.value == 1
        assert result.shape[2].step.value == 1

    def test_step_with_range(self):
        """A[1:10:3, :, :] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[1:10:3, :, :]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert result.shape[0].start.value == 1
        assert result.shape[0].end.value == 10
        assert result.shape[0].step.value == 3

    def test_negative_step(self):
        """A[::-1, :, :] 在3D张量上"""
        env = _make_3d_tensor_env()
        node = _parse_subscript('A[::-1, :, :]')
        result = _tensor_parse_by_view_range(node, env, 'X')

        assert result.shape[0].start.value == 0
        assert result.shape[0].end.value == math.inf
        assert result.shape[0].step.value == -1


class TestViewRangeErrorCases:
    """测试错误场景"""

    def test_too_many_indices(self):
        """索引数超过张量维度应报错"""
        env = _make_2d_tensor_env()
        node = _parse_subscript('A[0, 1, 2]')
        with pytest.raises(ValueError, match="下标维度过多"):
            _tensor_parse_by_view_range(node, env, 'X')

    def test_too_many_indices_with_ellipsis(self):
        """Ellipsis + 过多显式索引应报错（3个显式索引 + Ellipsis，但张量只有2维）"""
        env = _make_2d_tensor_env()
        node = _parse_subscript('A[0, 1, ..., 2]')
        with pytest.raises(ValueError, match="下标维度过多"):
            _tensor_parse_by_view_range(node, env, 'X')

    def test_ellipsis_zero_expansion_valid(self):
        """Ellipsis 展开0维是合法的（2D张量上 A[0, ..., 1]）"""
        env = _make_2d_tensor_env()
        node = _parse_subscript('A[0, ..., 1]')
        result = _tensor_parse_by_view_range(node, env, 'X')
        assert len(result.shape) == 2
        assert result.shape[0].start.value == 0
        assert result.shape[1].start.value == 1

    def test_non_tensor_subscript(self):
        """对非张量变量进行切片应报错"""
        env = SSAEnv()
        tensor = TensorIR(name='A', shape=[ConstExprIR(10)], dtype=DType.FP32, mem_loc=MemLoc.GM)
        env.write_var(tensor)
        # 修改 A 的版本名使其不再是 TensorIR（模拟非张量变量场景）
        # 直接测试一个不存在的变量
        node = _parse_subscript('B[0]')
        with pytest.raises(NameError):
            _tensor_parse_by_view_range(node, env, 'X')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
