# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math

from core.common.entity import DType, MemLoc
from core.frontend.dsl.grammar.tensor import Tensor


class TensorOp:
    """
    EXAMPLE
    TensorOp的基本格式为：
        第一个入参为 output tensor
        最后一个入参如果
            不是 Tensor类： 则最后一个入参为 TensorOp 的格式配置 ===> dict 格式
            是 Tensor类： 则最后一个入参也是 TensorOp 的一个输入 Tensor
        其他所有入参均是 Tensor 类， 表示 TensorOp 的输入Tensor

    运算里面需要实现的包括两个内容：
        1） 函数调用的记录，通过 parent.record_call实现
        2） 入参校验，是否是合法的入参格式
    以上两个内容，每类运算的：
        **共同的部分** 由 __basic_***_vector_op_validation(...) 里面实现。
        **独自的逻辑** 在各op内部独立实现。
    """

    def __init__(self, parent):
        self.parent = parent

    ###################################双目运算类########################################
    def __basic_binocular_vector_op_validation(self, dst: Tensor, src1: Tensor, src2: Tensor, op_name: str, config):
        """
        基础vector双目运算的入参校验
        """

        tensor_op = f'TensorOp.{op_name}'
        # step1. 调用记录
        self.parent.record_call(tensor_op, [dst.to_str()], [src1.to_str(), src2.to_str()], config)

        # step2. 参数校验： 1） 输入输出的形状、shape是否符合基本运算标准。 2） 输入输出的数据精度是否在支持范围内
        if dst.shape != src1.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")

        if dst.shape != src2.shape and not all(d == 1 for d in src2.shape):
            raise ValueError(f"{tensor_op} add only support [Vector,Vector] or [Vector,Scalar]")

        if dst.dtype != src1.dtype or dst.dtype != src2.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def add(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        self.__basic_binocular_vector_op_validation(dst, src1, src2, "add", config)

    def sub(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        self.__basic_binocular_vector_op_validation(dst, src1, src2, "sub", config)

    def mul(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        self.__basic_binocular_vector_op_validation(dst, src1, src2, "mul", config)

    def div(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        self.__basic_binocular_vector_op_validation(dst, src1, src2, "div", config)

    def max(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        self.__basic_binocular_vector_op_validation(dst, src1, src2, "max", config)

    def min(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        self.__basic_binocular_vector_op_validation(dst, src1, src2, "min", config)

    def __basic_scalar_vector_op_validation(self, dst: Tensor, src: Tensor, scalar: Tensor, op_name: str, config):
        tensor_op = f"TensorOp.{op_name}"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str(), scalar.to_str()], config)

        if dst.shape != src.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")
        if math.prod(scalar.shape) != 1:
            raise ValueError(f"{tensor_op} scalar shape mismatch")
        if dst.dtype != src.dtype or dst.dtype != scalar.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def adds(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        self.__basic_scalar_vector_op_validation(dst, src, scalar, "adds", config)

    def subs(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        self.__basic_scalar_vector_op_validation(dst, src, scalar, "subs", config)

    def muls(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        self.__basic_scalar_vector_op_validation(dst, src, scalar, "muls", config)

    def divs(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        self.__basic_scalar_vector_op_validation(dst, src, scalar, "divs", config)

    def maxs(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        self.__basic_scalar_vector_op_validation(dst, src, scalar, "maxs", config)

    def rsubs(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        self.__basic_scalar_vector_op_validation(dst, src, scalar, "rsubs", config)

    def equal(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        self.__basic_binocular_vector_op_validation(dst, src1, src2, "equal", config)

    def not_equal(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        tensor_op = "TensorOp.not_equal"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str(), scalar.to_str()], config)

        if dst.shape != src.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")
        if math.prod(scalar.shape) != 1:
            raise ValueError(f"{tensor_op} scalar shape mismatch")
        if src.dtype != scalar.dtype:
            raise ValueError(f"{tensor_op} input dtype mismatch")
        if dst.dtype != DType.BOOL:
            raise ValueError(f"{tensor_op} output dtype must be BOOL")

    def less(self, dst: Tensor, src: Tensor, scalar: Tensor, config: dict = None):
        tensor_op = "TensorOp.less"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str(), scalar.to_str()], config)

        if dst.shape != src.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")
        if math.prod(scalar.shape) != 1:
            raise ValueError(f"{tensor_op} scalar shape mismatch")
        if src.dtype != scalar.dtype:
            raise ValueError(f"{tensor_op} input dtype mismatch")
        if dst.dtype != DType.BOOL:
            raise ValueError(f"{tensor_op} output dtype must be BOOL")

    def select(self, dst: Tensor, src: Tensor, condition: Tensor, value: Tensor, config: dict = None):
        tensor_op = "TensorOp.select"
        self.parent.record_call(
            tensor_op,
            [dst.to_str()],
            [src.to_str(), condition.to_str(), value.to_str()],
            config,
        )

        if dst.shape != src.shape or dst.shape != condition.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")
        if math.prod(value.shape) != 1:
            raise ValueError(f"{tensor_op} value must be scalar")
        if dst.dtype != src.dtype or dst.dtype != value.dtype:
            raise ValueError(f"{tensor_op} data dtype mismatch")
        if condition.dtype != DType.BOOL:
            raise ValueError(f"{tensor_op} condition dtype must be BOOL")

    ###################################单目运算类########################################
    def __basic_monocular_vector_op_validation(self, dst: Tensor, src: Tensor, op_name: str, config):
        """
        基础vector单目运算的入参校验
        """
        tensor_op = f'TensorOp.{op_name}'
        # step1. 调用记录
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        # step2. 参数校验： 1） 输入输出的形状、shape是否符合基本运算标准。 2） 输入输出的数据精度是否在支持范围内
        if dst.shape != src.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")

        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def abs(self, dst: Tensor, src: Tensor, config: dict = None):
        self.__basic_monocular_vector_op_validation(dst, src, "abs", config)

    def exp(self, dst: Tensor, src: Tensor, config: dict = None):
        self.__basic_monocular_vector_op_validation(dst, src, "exp", config)

    def sqrt(self, dst: Tensor, src: Tensor, config: dict = None):
        self.__basic_monocular_vector_op_validation(dst, src, "sqrt", config)

    def rsqrt(self, dst: Tensor, src: Tensor, config: dict = None):
        self.__basic_monocular_vector_op_validation(dst, src, "rsqrt", config)

    def relu(self, dst: Tensor, src: Tensor, config: dict = None):
        self.__basic_monocular_vector_op_validation(dst, src, "relu", config)

    def log(self, dst: Tensor, src: Tensor, config: dict = None):
        self.__basic_monocular_vector_op_validation(dst, src, "log", config)

    def transpose(self, dst: Tensor, src: Tensor, config: dict = None):
        tensor_op = "TensorOp.transpose"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if math.prod(dst.shape) != math.prod(src.shape):
            raise ValueError(f"{tensor_op} tensor size mismatch")
        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    ###################################规约运算类########################################
    def __basic_reduce_vector_op_validation(self, dst: Tensor, src: Tensor, op_name: str, config):
        """
        基础vector reduce类运算的入参校验
        """
        tensor_op = f'TensorOp.{op_name}'

        # step1. 调用记录
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        # step2. 参数校验： 1） 输入输出的形状、shape是否符合基本运算标准。 2） 输入输出的数据精度是否在支持范围内

        # 规约轴输出 = 1， 其他轴输出 = 输入
        reduce_axis = config['reduce_axis']
        for d, src_shape in enumerate(src.shape):
            if d != reduce_axis:
                if dst.shape[d] != src_shape:
                    raise ValueError(f"{tensor_op} tensor shape mismatch")
            else:
                if dst.shape[d] != 1:
                    raise ValueError(f"{tensor_op} reduce_axis error")

        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def reduce_sum(self, dst: Tensor, src: Tensor, config: dict):
        """
        规约求和
        Args:
            dst:        output tensor
            src:        input tensor
            config:     reduce_axis 规约轴编号（从0开始）
        """
        self.__basic_reduce_vector_op_validation(dst, src, "reduce_sum", config)

    def reduce_max(self, dst: Tensor, src: Tensor, config: dict):
        """
        规约求max
        Args:
            dst:        output tensor
            src:        input tensor
            config:     reduce_axis 规约轴编号（从0开始）
        """
        self.__basic_reduce_vector_op_validation(dst, src, "reduce_max", config)

    def reduce_min(self, dst: Tensor, src: Tensor, config: dict):
        """
        规约求min
        Args:
            dst:        output tensor
            src:        input tensor
            config:     reduce_axis 规约轴编号（从0开始）
        """
        self.__basic_reduce_vector_op_validation(dst, src, "reduce_min", config)

    ###################################广播运算类########################################
    def broadcast(self, dst: Tensor, src: Tensor, config: dict = None):
        """
        广播复制
        Args:
            dst:        output tensor
            src:        input tensor
            config:

        Returns:

        """
        tensor_op = "TensorOp.broadcast"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

    def range(self, dst: Tensor, start: Tensor, end: Tensor, config: dict = None):
        tensor_op = "TensorOp.range"
        self.parent.record_call(tensor_op, [dst.to_str()], [start.to_str(), end.to_str()], config)

        if math.prod(start.shape) != 1 or math.prod(end.shape) != 1:
            raise ValueError(f"{tensor_op} start and end must be scalar")
        if dst.dtype != start.dtype or dst.dtype != end.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def random_uniform(self, dst: Tensor, config: dict = None):
        """Generate uniformly distributed random values directly into dst."""
        self.parent.record_call("TensorOp.random_uniform", [dst.to_str()], [], config)

    def tensor_move(self, dst: Tensor, src: Tensor, config: dict = None):
        """Move tensor data without vector arithmetic."""
        tensor_op = "TensorOp.tensor_move"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if math.prod(dst.shape) != math.prod(src.shape):
            raise ValueError(f"{tensor_op} tensor size mismatch")
        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def sparse_cube_load(self, dst: Tensor, src: Tensor, config: dict = None):
        """Model sparse cube-side GM/L2 to L1 loads without materializing UB data."""
        tensor_op = "TensorOp.sparse_cube_load"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if dst.mem_loc != MemLoc.L1:
            raise ValueError(f"{tensor_op} dst must be in L1")
        if src.mem_loc not in (MemLoc.GM, MemLoc.L2):
            raise ValueError(f"{tensor_op} src must be in GM or L2")
        if math.prod(dst.shape) != math.prod(src.shape):
            raise ValueError(f"{tensor_op} tensor size mismatch")
        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def as_strided(self, dst: Tensor, src: Tensor, config: dict = None):
        """Materialize a strided view into a dense output tensor."""
        tensor_op = "TensorOp.as_strided"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def tile(self, dst: Tensor, src: Tensor, config: dict = None):
        """Repeat src values to fill dst."""
        tensor_op = "TensorOp.tile"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if math.prod(dst.shape) < math.prod(src.shape):
            raise ValueError(f"{tensor_op} output size must be >= input size")
        if math.prod(dst.shape) % math.prod(src.shape) != 0:
            raise ValueError(f"{tensor_op} output size must be a multiple of input size")
        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def pack(self, dst: Tensor, src: Tensor, config: dict = None):
        """Arrange multiple logical inputs along a newly inserted axis."""
        tensor_op = "TensorOp.pack"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if math.prod(dst.shape) != math.prod(src.shape):
            raise ValueError(f"{tensor_op} input and output sizes must match")
        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def strided_slice(self, dst: Tensor, src: Tensor, config: dict = None):
        """Materialize selected strided elements into a dense output tensor."""
        tensor_op = "TensorOp.strided_slice"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if math.prod(dst.shape) != math.prod(src.shape):
            raise ValueError(f"{tensor_op} source and output sizes must match")
        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def index_put(
        self,
        dst: Tensor,
        src: Tensor,
        indices: Tensor,
        values: Tensor,
        config: dict = None,
    ):
        """Update indexed positions while materializing the complete output."""
        tensor_op = "TensorOp.index_put"
        self.parent.record_call(
            tensor_op,
            [dst.to_str()],
            [src.to_str(), indices.to_str(), values.to_str()],
            config,
        )

        if dst.shape != src.shape:
            raise ValueError(f"{tensor_op} source and output shapes must match")
        if dst.dtype != src.dtype or dst.dtype != values.dtype:
            raise ValueError(f"{tensor_op} data tensor dtype mismatch")

    def bitsort(self, dst: Tensor, src: Tensor, config: dict = None):
        """Sort values along the last tensor dimension."""
        tensor_op = "TensorOp.bitsort"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if dst.shape != src.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")
        if dst.dtype != src.dtype:
            raise ValueError(f"{tensor_op} tensor dtype mismatch")

    def sort_indices(self, dst: Tensor, src: Tensor, config: dict = None):
        """Materialize indices produced by the corresponding bitsort."""
        tensor_op = "TensorOp.sort_indices"
        self.parent.record_call(tensor_op, [dst.to_str()], [src.to_str()], config)

        if dst.shape != src.shape:
            raise ValueError(f"{tensor_op} tensor shape mismatch")
        if dst.dtype != DType.INT32:
            raise ValueError(f"{tensor_op} output dtype must be INT32")

    ###################################矩阵乘运算类########################################
    def __basic_gemm_cube_op_validation(self, dst: Tensor, src1: Tensor, src2: Tensor, op_name: str, config: dict):
        """
        基础cube运算 gemm类运算的入参校验
        """
        tensor_op = f'TensorOp.{op_name}'

        # step1. 调用记录
        self.parent.record_call(tensor_op, [dst.to_str()], [src1.to_str(), src2.to_str()], config)

        # step2. 参数校验： 1） 输入输出的形状、shape是否符合基本运算标准。 2） 输入输出的数据精度是否在支持范围内
        # 形状校验：仅支持二维tensor
        if len(src1.shape) != 2 or len(src2.shape) != 2 or len(dst.shape) != 2:
            raise ValueError(f"{tensor_op} only support 2D Tensor")

        shape1 = src1.shape
        shape2 = src2.shape
        shape3 = dst.shape

        # 转置
        if config and 'transpose_B' in config.keys() and config['transpose_B']:
            k, n = src2.shape
            shape2 = [n, k]

        # 形状校验： MKN风格
        if (
                # M
                (shape1[0] != shape3[0]) or
                # K
                (shape1[1] != shape2[1]) or
                # N
                (shape2[0] != shape3[1])
        ):
            raise ValueError(f"{tensor_op} shape error")

        # 输入数据格式必须相同
        if src1.dtype != src2.dtype:
            raise ValueError(f"{tensor_op} src1.dtype must be equal to src2.dtype")

        # 支持的数据精度 NEXT 待补充完全
        d_type_set = {
            (DType.FP16, DType.FP32),
            (DType.FP16, DType.FP16),
            (DType.BF16, DType.FP32),
            (DType.BF16, DType.BF16),
            (DType.INT8, DType.INT32),
        }
        if (src1.dtype, dst.dtype) not in d_type_set:
            raise ValueError(f"{tensor_op} not support src.dtype + dst.dtype")

    def gemm(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict):
        """
        一般矩阵乘，仅支持 二维张量的输入，格式为 [M,K]@[K,N] = [M,N]
        Args:
            dst:        output tensor
            src1:       左矩阵
            src2:       右矩阵
            config:     transpose_B: 是否转置右矩阵，转置后为 [K,N]格式，否则为[N,K]格式
        """
        self.__basic_gemm_cube_op_validation(dst, src1, src2, "gemm", config)

    ###################################输入输出标记########################################

    def load(self, dst: Tensor):
        """标记输入"""
        pass

    def store(self, src: Tensor):
        """标记输出"""
        pass

    ###################################卷积运算类########################################
    def __basic_conv_cube_op_validation(self, dst: Tensor, src1: Tensor, src2: Tensor, op_name: str, config: dict):
        # NEXT 待完善
        pass

    def conv2d(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict):
        # NEXT 待完善
        self.__basic_conv_cube_op_validation(dst, src1, src2, "conv2d", config)

    def conv3d(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict):
        # NEXT 待完善
        self.__basic_conv_cube_op_validation(dst, src1, src2, "conv3d", config)

    ###################################尚未确认或者封装的Tensor级别OP，后续统一适配########################################
    def duplicate(self, dst: Tensor, config: dict = None):
        pass

    def vcmpvs(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        pass

    def null_op(self, dst: Tensor, src1: Tensor, config: dict = None):
        pass

    def view(self, dst: Tensor, src: Tensor, config: dict = None):
        pass

    def cmpv_eq(self, dst: Tensor, src1: Tensor, src2: Tensor, config: dict = None):
        pass

    def cast(self, dst: Tensor, src: Tensor, config: dict = None):
        pass

    def copy(self, dst: Tensor, src: Tensor, config: dict = None):
        """如果输入输出都在UB，则会对接到VCOPY指令上"""
        pass
