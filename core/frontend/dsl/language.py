# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class TensorAnnotation:
    """处理 `TensorAnnotation` 的职责。"""
    shape: tuple[Any, ...]
    dtype: Any
    strides: tuple[Any, ...] | None = None


class _NoopContext:
    """处理 `_NoopContext` 的职责。"""
    def __init__(self, *values):
        """初始化实例。"""
        self._values = values

    def __enter__(self):
        """实现对应的 Python 协议。"""
        if len(self._values) == 1:
            return self._values[0]
        return self._values

    def __exit__(self, exc_type, exc, tb):
        """实现对应的 Python 协议。"""
        return False


class _Pipe:
    """处理 `_Pipe` 的职责。"""
    def __getitem__(self, item):
        """实现对应的 Python 协议。"""
        return None

    def view(self, *, shape=None, dtype=None, strides=None):
        """Alias the slot from its origin. Strides are in elements of the view dtype."""
        return self

    def push(self, token=0, *, slot=None, stage=0, fanout=None):
        """压入当前对象相关内容。"""
        return None

    def pop(self, token=0, *, consumer=None, stage=0):
        """弹出当前对象相关内容。"""
        return None


class _ComputeNamespace:
    def get_acc_val(self, *args, **kwargs):
        """Read the reduction accumulator, retaining its producer dependency."""
        return None

    def set_value(self, *args, **kwargs):
        """LocalTensor.SetValue from a scalar register."""
        return None

    def scalar_expr(self, *args, **kwargs):
        """Native scalar FP32 expression; evaluated by the selected backend."""
        return None

    def adds_register(self, *args, **kwargs):
        """Adds with a runtime scalar dependency."""
        return None

    def muls_register(self, *args, **kwargs):
        """Muls with a runtime scalar dependency."""
        return None

    def gelu(self, *args, **kwargs):
        """Ascend C Gelu with an explicit temporary UB buffer."""
        return None

    """处理 `_ComputeNamespace` 的职责。"""
    def add(self, *args, **kwargs):
        """添加当前对象相关内容。"""
        return None

    def adds(self, *args, **kwargs):
        """处理 `adds` 的职责。"""
        return None

    def sub(self, *args, **kwargs):
        """处理 `sub` 的职责。"""
        return None

    def mul(self, *args, **kwargs):
        """处理 `mul` 的职责。"""
        return None

    def div(self, *args, **kwargs):
        """处理 `div` 的职责。"""
        return None

    def max(self, *args, **kwargs):
        """处理 `max` 的职责。"""
        return None

    def min(self, *args, **kwargs):
        """处理 `min` 的职责。"""
        return None

    def mins(self, *args, **kwargs):
        """Ascend C Mins scalar-clamp API."""
        return None

    def reinterpret_cast(self, *args, **kwargs):
        """LocalTensor.ReinterpretCast view alias; no data movement."""
        return None

    def sum(self, *args, **kwargs):
        """Ascend C Sum with SumParams."""
        return None

    def cumsum_ascend_c(self, *args, **kwargs):
        """Ascend C CumSum with workspace/config."""
        return None

    def equal(self, *args, **kwargs):
        """处理 `equal` 的职责。"""
        return None

    def greater_equal(self, *args, **kwargs):
        """处理 `greater_equal` 的职责。"""
        return None

    def select(self, *args, **kwargs):
        """处理 `select` 的职责。"""
        return None

    def abs(self, *args, **kwargs):
        """处理 `abs` 的职责。"""
        return None

    def exp(self, *args, **kwargs):
        """处理 `exp` 的职责。"""
        return None

    def leaky_relu(self, *args, **kwargs):
        """处理 `leaky_relu` 的职责。"""
        return None

    def duplicate(self, *args, **kwargs):
        """处理 `duplicate` 的职责。"""
        return None

    def brcb(self, *args, **kwargs):
        """处理 `brcb` 的职责。"""
        return None

    def data_copy_ub2ub(self, *args, **kwargs):
        """处理 `data_copy_ub2ub` 的职责。"""
        return None

    def block_reduce_max(self, *args, **kwargs):
        """处理 `block_reduce_max` 的职责。"""
        return None

    def block_reduce_min(self, *args, **kwargs):
        """处理 `block_reduce_min` 的职责。"""
        return None

    def block_reduce_sum(self, *args, **kwargs):
        """处理 `block_reduce_sum` 的职责。"""
        return None

    def whole_reduce_max(self, *args, **kwargs):
        """处理 `whole_reduce_max` 的职责。"""
        return None

    def whole_reduce_min(self, *args, **kwargs):
        """处理 `whole_reduce_min` 的职责。"""
        return None

    def whole_reduce_sum(self, *args, **kwargs):
        """处理 `whole_reduce_sum` 的职责。"""
        return None

    def data_copy(self, *args, **kwargs):
        """处理 `data_copy` 的职责。"""
        return None

    def data_copy_pad(self, *args, **kwargs):
        """处理 `data_copy_pad` 的职责。"""
        return None

    def fixpipe(self, *args, **kwargs):
        """处理 `fixpipe` 的职责。"""
        return None

    def sync_all(self, *args, **kwargs):
        """处理 `sync_all` 的职责。"""
        return None

    def pipe_barrier(self, *args, **kwargs):
        """Ascend C PipeBarrier API."""
        return None

    def source_event(self, *args, **kwargs):
        """Unpriced source-semantic event used when a helper/runtime contract is not a TileOp."""
        return None

    def trans_data_to_5hd(self, *args, **kwargs):
        """处理 `trans_data_to_5hd` 的职责。"""
        return None

    def set_load_data_repeat(self, *args, **kwargs):
        """设置load data repeat相关内容。"""
        return None

    def load_data(self, *args, **kwargs):
        """加载data相关内容。"""
        return None

    def load_data_with_transpose(self, *args, **kwargs):
        """加载data with transpose相关内容。"""
        return None

    def set_fmatrix(self, *args, **kwargs):
        """设置fmatrix相关内容。"""
        return None

    def set_hf32(self, *args, **kwargs):
        """设置hf32相关内容。"""
        return None

    def set_hf32_mode(self, *args, **kwargs):
        """设置hf32 mode相关内容。"""
        return None

    def data_cache_clean_and_invalid(self, *args, **kwargs):
        """处理 `data_cache_clean_and_invalid` 的职责。"""
        return None

    def set_l2_cache_hint(self, *args, **kwargs):
        """设置l2 cache hint相关内容。"""
        return None

    def set_atomic_add(self, *args, **kwargs):
        """设置atomic add相关内容。"""
        return None

    def set_atomic_max(self, *args, **kwargs):
        """设置atomic max相关内容。"""
        return None

    def set_atomic_min(self, *args, **kwargs):
        """设置atomic min相关内容。"""
        return None

    def set_atomic_none(self, *args, **kwargs):
        """设置atomic none相关内容。"""
        return None

    def layer_norm(self, *args, **kwargs):
        """处理 `layer_norm` 的职责。"""
        return None

    def normalize(self, *args, **kwargs):
        """规范化当前对象相关内容。"""
        return None

    def matmul_set_tensor_a(self, *args, **kwargs):
        """处理 `matmul_set_tensor_a` 的职责。"""
        return None

    def matmul_set_tensor_b(self, *args, **kwargs):
        """处理 `matmul_set_tensor_b` 的职责。"""
        return None

    def matmul_set_bias(self, *args, **kwargs):
        """处理 `matmul_set_bias` 的职责。"""
        return None

    def matmul_set_org_shape(self, *args, **kwargs):
        """处理 `matmul_set_org_shape` 的职责。"""
        return None

    def matmul_set_single_shape(self, *args, **kwargs):
        """处理 `matmul_set_single_shape` 的职责。"""
        return None

    def matmul_iterate(self, *args, **kwargs):
        """处理 `matmul_iterate` 的职责。"""
        return None

    def matmul_iterate_all(self, *args, **kwargs):
        """处理 `matmul_iterate_all` 的职责。"""
        return None

    def matmul_wait_iterate_all(self, *args, **kwargs):
        """处理 `matmul_wait_iterate_all` 的职责。"""
        return None

    def matmul_get_tensor_c(self, *args, **kwargs):
        """处理 `matmul_get_tensor_c` 的职责。"""
        return None

    def matmul_end(self, *args, **kwargs):
        """处理 `matmul_end` 的职责。"""
        return None

    def select_with_bytes_mask(self, *args, **kwargs):
        """处理 `select_with_bytes_mask` 的职责。"""
        return None

    def compare_scalar(self, *args, **kwargs):
        """处理 `compare_scalar` 的职责。"""
        return None

    def compare(self, *args, **kwargs):
        """处理 `compare` 的职责。"""
        return None

    def set_cmp_mask(self, *args, **kwargs):
        """设置cmp mask相关内容。"""
        return None

    def sigmoid(self, *args, **kwargs):
        """处理 `sigmoid` 的职责。"""
        return None

    def swish(self, *args, **kwargs):
        """处理 `swish` 的职责。"""
        return None

    def tanh(self, *args, **kwargs):
        """处理 `tanh` 的职责。"""
        return None

    def power(self, *args, **kwargs):
        """处理 `power` 的职责。"""
        return None

    def softmax(self, *args, **kwargs):
        """处理 `softmax` 的职责。"""
        return None

    def softmax_flash_v2(self, *args, **kwargs):
        """处理 `softmax_flash_v2` 的职责。"""
        return None

    def sort(self, *args, **kwargs):
        """处理 `sort` 的职责。"""
        return None

    def sort_pairs(self, *args, **kwargs):
        """Sort 32-bit key/index pairs in UB using Sort32 and a merge tree."""
        return None

    def merge_pairs(self, *args, **kwargs):
        """Merge selected sorted UB queues; retain selection-buffer dependency."""
        return None

    def sort32(self, *args, **kwargs):
        """处理 `sort32` 的职责。"""
        return None

    def mrg_sort(self, *args, **kwargs):
        """处理 `mrg_sort` 的职责。"""
        return None

    def gather_mask(self, *args, **kwargs):
        """处理 `gather_mask` 的职责。"""
        return None

    def extract(self, *args, **kwargs):
        """处理 `extract` 的职责。"""
        return None

    def arith_progression(self, *args, **kwargs):
        """处理 `arith_progression` 的职责。"""
        return None

    def init_global_memory(self, *args, **kwargs):
        """初始化global memory相关内容。"""
        return None

    def ln(self, *args, **kwargs):
        """处理 `ln` 的职责。"""
        return None

    def log(self, *args, **kwargs):
        """处理 `log` 的职责。"""
        return None

    def rsqrt(self, *args, **kwargs):
        """Ascend C Rsqrt: native FP16/FP32 reciprocal square root."""
        return None

    def sqrt(self, *args, **kwargs):
        """处理 `sqrt` 的职责。"""
        return None

    def relu(self, *args, **kwargs):
        """处理 `relu` 的职责。"""
        return None

    def cast(self, *args, **kwargs):
        """处理 `cast` 的职责。"""
        return None

    def muls(self, *args, **kwargs):
        """处理 `muls` 的职责。"""
        return None

    def axpy(self, *args, **kwargs):
        """处理 `axpy` 的职责。"""
        return None

    def fill(self, *args, **kwargs):
        """处理 `fill` 的职责。"""
        return None

    def topk(self, *args, **kwargs):
        """处理 `topk` 的职责。"""
        return None

    def cumsum(self, *args, **kwargs):
        """处理 `cumsum` 的职责。"""
        return None

    def scalar_aiv(self, *args, **kwargs):
        """处理 `scalar_aiv` 的职责。"""
        return None

    def sparse_cube_load(self, *args, **kwargs):
        """处理 `sparse_cube_load` 的职责。"""
        return None

    def gemm(self, *args, **kwargs):
        """处理 `gemm` 的职责。"""
        return None

    def reduce_sum(self, *args, **kwargs):
        """处理 `reduce_sum` 的职责。"""
        return None

    def reduce_max(self, *args, **kwargs):
        """处理 `reduce_max` 的职责。"""
        return None

    def reduce_min(self, *args, **kwargs):
        """处理 `reduce_min` 的职责。"""
        return None

    def broadcast(self, *args, **kwargs):
        """处理 `broadcast` 的职责。"""
        return None

    def view(self, *args, **kwargs):
        """处理 `view` 的职责。"""
        return None


class _AllocNamespace:
    """处理 `_AllocNamespace` 的职责。"""
    def gm(self, *args, **kwargs):
        """处理 `gm` 的职责。"""
        return None

    def ub(self, *args, **kwargs):
        """处理 `ub` 的职责。"""
        return None

    def l1(self, *args, **kwargs):
        """处理 `l1` 的职责。"""
        return None

    def l0a(self, *args, **kwargs):
        """处理 `l0a` 的职责。"""
        return None

    def l0b(self, *args, **kwargs):
        """处理 `l0b` 的职责。"""
        return None

    def l0c(self, *args, **kwargs):
        """处理 `l0c` 的职责。"""
        return None

    def reg(self, *args, **kwargs):
        # Vector-register scratch tensor for use inside a VF segment.
        """处理 `reg` 的职责。"""
        return None


class _SyncNamespace:
    """处理 `_SyncNamespace` 的职责。"""
    def barrier_all(self, *args, **kwargs):
        """处理 `barrier_all` 的职责。"""
        return None


class _VinstNamespace:
    """处理 `_VinstNamespace` 的职责。"""

    def __getattr__(self, name):
        # Any attribute access yields a no-op callable; unknown mnemonics are
        # rejected later by VInst.from_str during lowering.
        """实现对应的 Python 协议。"""
        return lambda *args, **kwargs: None


class _TNamespace:
    """处理 `_TNamespace` 的职责。"""
    AIC = "AIC"
    AIV = "AIV"
    MIX = "MIX"
    compute = _ComputeNamespace()
    alloc = _AllocNamespace()
    sync = _SyncNamespace()
    vinst = _VinstNamespace()

    def prim_func(self, func: Callable) -> Callable:
        """处理 `prim_func` 的职责。"""
        func.__tilesim_dsl__ = True
        return func

    def Tensor(self, shape, dtype, *, strides=None):
        """处理 `Tensor` 的职责。"""
        return TensorAnnotation(tuple(shape), dtype, tuple(strides) if strides is not None else None)

    def define_symbol(self, num: int):
        """处理 `define_symbol` 的职责。"""
        symbols = tuple(f"s{i}" for i in range(num))
        return symbols[0] if num == 1 else symbols

    def task(self, *args, **kwargs):
        """处理 `task` 的职责。"""
        grid = kwargs.get("grid")
        if grid is None and len(args) >= 2:
            grid = args[1]
        rank = len(grid) if isinstance(grid, tuple | list) else 1
        return _NoopContext(*range(rank))

    def vf(self, *args, **kwargs):
        # ``with T.vf(...)`` marks a vector-function segment. Runtime is a no-op
        # context manager; the config kwargs are read from the AST by the lowerer.
        """处理 `vf` 的职责。"""
        return _NoopContext()

    def membar(self, barrier="VST_VLD"):
        """Mark a VF-local memory barrier; interpreted by AST lowering."""
        from core.common.entity import VfMembarType
        VfMembarType(barrier)

    def scalar(self, value, *, dtype="uint32"):
        """Declare a typed VF scalar operand for dependency modeling only.

        ``value`` records the source expression in frontend metadata; it is
        not transmitted as an initial value to VFSim. This emits no scalar
        assignment, reset, or timing instruction, even inside a VF loop.
        Use explicit instruction scalar=/shift= operands for immediates.
        """
        return value

    def QueuePipe(
        self, workspace=None, *, shape=None, dtype="float16", mem_loc="GM",
        capacity=None, producers=1, fanout=1, bind="same_cv_group", fixed_slots=False, ordered_tokens=False,
    ):
        """One reader consumes each token after all producers have published it."""
        return _Pipe()

    def BroadcastPipe(
        self, workspace=None, *, shape=None, dtype="float16", mem_loc="GM",
        capacity=None, producers=1, fanout=2, bind="same_cv_group", fixed_slots=False, ordered_tokens=False,
    ):
        """All logical readers consume the same token before its slot is released."""
        return _Pipe()

    def copy(self, *args, **kwargs):
        """处理 `copy` 的职责。"""
        return None

    def scatter(self, *args, **kwargs):
        """处理 `scatter` 的职责。"""
        return None

    def serial(self, end, **kwargs):
        # ``unroll`` (and any other kwarg) is consumed by the AST lowerer inside a
        # VF segment; at runtime we simply iterate the range.
        """处理 `serial` 的职责。"""
        return range(end)

    def ceildiv(self, a, b):
        """处理 `ceildiv` 的职责。"""
        return (a + b - 1) // b

    def min(self, a, b):
        """处理 `min` 的职责。"""
        return min(a, b)

    def max(self, a, b):
        """处理 `max` 的职责。"""
        return max(a, b)


T = _TNamespace()
