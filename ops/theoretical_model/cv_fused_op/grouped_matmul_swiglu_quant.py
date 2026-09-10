# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from dataclasses import dataclass, field
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.common.backend_config import BackendConfig
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.basic_operator import OperatorExtraParam, OperatorResult
from core.pipeline.tilesim_theo.dsl_to_theo_sim import dsl_to_theo_sim
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator


GROUP_M, GROUP_K, GROUP_N, SCALE_DTYPE = T.define_symbol(4)


def grouped_matmul_swiglu_quant(
    x: Tensor(shape=[GROUP_M, GROUP_K], dtype=DType.INT8, mem_loc=MemLoc.GM),
    weight: Tensor(shape=[GROUP_N, GROUP_K], dtype=DType.INT8, mem_loc=MemLoc.GM),
    weight_scale: Tensor(shape=[GROUP_N], dtype=SCALE_DTYPE, mem_loc=MemLoc.GM),
    x_scale: Tensor(shape=[GROUP_M, 1], dtype=DType.FP32, mem_loc=MemLoc.GM),
    quantized: Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.INT8, mem_loc=MemLoc.GM),
    output_scale: Tensor(shape=[GROUP_M, 1], dtype=DType.FP32, mem_loc=MemLoc.GM),
):
    """One expert of A8W8 GroupedMatmul + dequant + SwiGLU + per-token quant."""
    accum = Tensor(shape=[GROUP_M, GROUP_N], dtype=DType.INT32, mem_loc=MemLoc.L0C)
    accum_fp32 = Tensor(shape=[GROUP_M, GROUP_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    weight_scale_fp32 = Tensor(shape=[GROUP_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    weight_scale_bc = Tensor(shape=[GROUP_M, GROUP_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_scale_bc = Tensor(shape=[GROUP_M, GROUP_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    dequantized = Tensor(shape=[GROUP_M, GROUP_N], dtype=DType.FP32, mem_loc=MemLoc.UB)

    gate = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    up = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    neg_gate = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    exp_neg_gate = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sigmoid_den = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    silu = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    activated = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)

    activated_abs = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    row_max = Tensor(shape=[GROUP_M, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    row_max_safe = Tensor(shape=[GROUP_M, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    quant_scale = Tensor(shape=[GROUP_M, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    quant_scale_bc = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    scaled = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP32, mem_loc=MemLoc.UB)
    quantized_int32 = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.INT32, mem_loc=MemLoc.UB)
    quantized_fp16 = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.FP16, mem_loc=MemLoc.UB)
    quantized_ub = Tensor(shape=[GROUP_M, GROUP_N // 2], dtype=DType.INT8, mem_loc=MemLoc.UB)

    minus_one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    epsilon = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    int8_bound = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(accum, x, weight)
    T.TensorOp.cast(accum_fp32, accum)
    T.TensorOp.cast(weight_scale_fp32, weight_scale)
    T.TensorOp.broadcast(weight_scale_bc, weight_scale_fp32)
    T.TensorOp.broadcast(x_scale_bc, x_scale)
    T.TensorOp.mul(dequantized, accum_fp32, weight_scale_bc)
    T.TensorOp.mul(dequantized, dequantized, x_scale_bc)

    T.TensorOp.view(gate, dequantized)
    T.TensorOp.view(up, dequantized)
    T.TensorOp.muls(neg_gate, gate, minus_one)
    T.TensorOp.exp(exp_neg_gate, neg_gate)
    T.TensorOp.adds(sigmoid_den, exp_neg_gate, one)
    T.TensorOp.div(silu, gate, sigmoid_den)
    T.TensorOp.mul(activated, silu, up)

    T.TensorOp.abs(activated_abs, activated)
    T.TensorOp.reduce_max(row_max, activated_abs, config={"reduce_axis": 1})
    T.TensorOp.maxs(row_max_safe, row_max, epsilon)
    T.TensorOp.divs(quant_scale, row_max_safe, int8_bound)
    T.TensorOp.broadcast(quant_scale_bc, quant_scale)
    T.TensorOp.div(scaled, activated, quant_scale_bc)
    T.TensorOp.cast(quantized_int32, scaled)
    T.TensorOp.cast(quantized_fp16, quantized_int32)
    T.TensorOp.cast(quantized_ub, quantized_fp16)
    T.TensorOp.store(quantized_ub)
    T.TensorOp.store(quant_scale)


@dataclass
class GroupedMatmulSwigluQuantExtraParam(OperatorExtraParam):
    group_list: list[int] = field(default_factory=list)
    group_list_type: int = 0
    dequant_mode: int = 0
    dequant_dtype: int = 0
    quant_mode: int = 0
    quant_dtype: int = 0


@op_registry.register(OpType.GroupedMatmulSwigluQuant, BackendType.THEO)
class TheoGroupedMatmulSwigluQuant(TheoreticalOperator):
    """Theoretical model for the A8W8 interface on Atlas A2/A3/B4-class configs."""

    operator_dsl = grouped_matmul_swiglu_quant
    extra_param_class = GroupedMatmulSwigluQuantExtraParam

    def _input_dict_dimensions(self) -> tuple[int, int, int, int]:
        input_dict = self.op_input.input_dict
        return (
            int(input_dict["m"]),
            int(input_dict["k"]),
            int(input_dict["n_dynamic"]),
            int(input_dict["experts"]),
        )

    def _weight_shape(self) -> tuple[int, int, int]:
        weight_shape = self.op_input.input_shapes[1]
        if len(weight_shape) == 5:
            experts, n1, k1, k0, n0 = weight_shape
            if k0 != 16 or n0 != 32:
                raise ValueError(
                    "[TheoOp.grouped_matmul_swiglu_quant]: "
                    "non-transposed FRACTAL_NZ weight must end with [16, 32]"
                )
            return experts, k1 * k0, n1 * n0
        if len(weight_shape) == 3:
            experts, k_size, n_size = weight_shape
            return experts, k_size, n_size
        raise ValueError(
            "[TheoOp.grouped_matmul_swiglu_quant]: "
            "weight must be [E,K,N] or non-transposed NZ [E,N/32,K/16,16,32]"
        )

    def _group_sizes(self) -> list[int]:
        if self.op_input.input_dict:
            group_list = list(self.op_input.input_dict["group_list"])
            group_list_type = int(self.op_input.input_dict.get("group_list_type", 0))
        else:
            param = self.op_input.param
            group_list = list(param.group_list)
            group_list_type = param.group_list_type

        if group_list_type == 0:
            return [group_list[0]] + [
                group_list[index] - group_list[index - 1]
                for index in range(1, len(group_list))
            ]
        return group_list

    def _input_check(self):
        if self.op_input.input_dict:
            self._check_input_dict()
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        param = self.op_input.param

        if len(input_shapes) != 5:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: inputs len must be 5")
        if len(output_shapes) != 2:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: outputs len must be 2")
        if len(input_dtypes) != 5 or len(output_dtypes) != 2:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: dtype count mismatch")
        if len(input_shapes[0]) != 2:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: x must be [M,K]")

        physical_m, x_k = input_shapes[0]
        experts, weight_k, n_size = self._weight_shape()
        if x_k != weight_k:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: x K must match weight K")
        if n_size % 2:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: weight N must be even")
        if input_shapes[2] != [experts, n_size]:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: weight_scale must be [E,N]"
            )
        if input_shapes[3] != [physical_m]:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: x_scale must be [M]")
        if input_shapes[4] != [experts]:
            raise ValueError("[TheoOp.grouped_matmul_swiglu_quant]: group_list shape must be [E]")
        if output_shapes[0] != [physical_m, n_size // 2]:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: quantized output must be [M,N/2]"
            )
        if output_shapes[1] not in ([physical_m], [physical_m, 1]):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: output_scale must be [M] or [M,1]"
            )

        if input_dtypes[0] != DType.INT8 or input_dtypes[1] != DType.INT8:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: current theoretical model supports A8W8 only"
            )
        if input_dtypes[2] not in (DType.FP16, DType.BF16, DType.FP32):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: weight_scale must be FP16/BF16/FP32"
            )
        if input_dtypes[3] != DType.FP32 or input_dtypes[4] != DType.INT64:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: x_scale/group_list must be FP32/INT64"
            )
        if output_dtypes != [DType.INT8, DType.FP32]:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: outputs must be INT8 and FP32"
            )

        if param.group_list_type not in (0, 1):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: group_list_type must be 0 or 1"
            )
        if len(param.group_list) != experts:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: group_list values must have length E"
            )
        if any(not isinstance(value, int) or value < 0 for value in param.group_list):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: group_list values must be non-negative integers"
            )
        if param.group_list_type == 0 and any(
            left > right for left, right in zip(param.group_list, param.group_list[1:])
        ):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: cumsum group_list must be non-decreasing"
            )

        group_sizes = self._group_sizes()
        if sum(group_sizes) <= 0 or sum(group_sizes) > physical_m:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: effective grouped rows must be in (0,M]"
            )
        if any(
            value != 0
            for value in (
                param.dequant_mode,
                param.dequant_dtype,
                param.quant_mode,
                param.quant_dtype,
            )
        ):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: current A8W8 model only supports mode 0"
            )

    def _check_input_dict(self):
        input_dict = self.op_input.input_dict
        required_keys = {
            "m",
            "k",
            "n_dynamic",
            "experts",
            "n1",
            "k1",
            "n0",
            "k0",
            "input_dtype",
            "weight_scale_dtype",
            "x_scale_dtype",
            "group_dtype",
            "group_list",
        }
        missing_keys = sorted(required_keys - input_dict.keys())
        if missing_keys:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: missing required input_dict "
                f"keys {missing_keys}"
            )

        physical_m, group_k, group_n, experts = self._input_dict_dimensions()
        n1 = int(input_dict["n1"])
        k1 = int(input_dict["k1"])
        n0 = int(input_dict["n0"])
        k0 = int(input_dict["k0"])
        if any(value <= 0 for value in (physical_m, group_k, group_n, experts, n1, k1, n0, k0)):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: dimensions must be positive"
            )
        if group_k != k1 * k0 or group_n != n1 * n0:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: input_dict K/N must match "
                "non-transposed FRACTAL_NZ dimensions"
            )
        if group_n % 2:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: weight N must be even"
            )

        input_dtype = DType.from_str(input_dict["input_dtype"])
        weight_scale_dtype = DType.from_str(input_dict["weight_scale_dtype"])
        x_scale_dtype = DType.from_str(input_dict["x_scale_dtype"])
        group_dtype = DType.from_str(input_dict["group_dtype"])
        output_dtype = DType.from_str(
            input_dict.get("output_dtype", input_dict["input_dtype"])
        )
        out_scale_dtype = DType.from_str(
            input_dict.get("out_scale_dtype", input_dict["x_scale_dtype"])
        )
        if input_dtype != DType.INT8:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: current theoretical model supports A8W8 only"
            )
        if weight_scale_dtype not in (DType.FP16, DType.BF16, DType.FP32):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: weight_scale must be FP16/BF16/FP32"
            )
        if x_scale_dtype != DType.FP32 or group_dtype not in (DType.INT32, DType.INT64):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: x_scale/group_list must be "
                "FP32 and INT32/INT64"
            )
        if output_dtype != DType.INT8 or out_scale_dtype != DType.FP32:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: outputs must be INT8 and FP32"
            )

        group_list = input_dict["group_list"]
        group_list_type = int(input_dict.get("group_list_type", 0))
        self._validate_group_list(group_list, group_list_type, experts, physical_m)

        mode_keys = ("dequant_mode", "dequant_dtype", "quant_mode", "quant_dtype")
        if any(int(input_dict.get(key, 0)) != 0 for key in mode_keys):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: current A8W8 model only supports mode 0"
            )

    @staticmethod
    def _validate_group_list(
        group_list: list[int],
        group_list_type: int,
        experts: int,
        physical_m: int,
    ):
        if group_list_type not in (0, 1):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: group_list_type must be 0 or 1"
            )
        if not isinstance(group_list, (list, tuple)) or len(group_list) != experts:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: group_list values must have length E"
            )
        if any(not isinstance(value, int) or value < 0 for value in group_list):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: group_list values must be "
                "non-negative integers"
            )
        if group_list_type == 0 and any(
            left > right for left, right in zip(group_list, group_list[1:])
        ):
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: cumsum group_list must be non-decreasing"
            )

        if group_list_type == 0:
            group_sizes = [group_list[0]] + [
                group_list[index] - group_list[index - 1]
                for index in range(1, len(group_list))
            ]
        else:
            group_sizes = list(group_list)
        if sum(group_sizes) <= 0 or sum(group_sizes) > physical_m:
            raise ValueError(
                "[TheoOp.grouped_matmul_swiglu_quant]: effective grouped rows must be in (0,M]"
            )

    def _dynamic_shape_for_group(self, group_m: int) -> dict[str, Any]:
        if self.op_input.input_dict:
            _, group_k, group_n, _ = self._input_dict_dimensions()
            scale_dtype = DType.from_str(
                self.op_input.input_dict["weight_scale_dtype"]
            )
        else:
            _, group_k = self.op_input.input_shapes[0]
            _, _, group_n = self._weight_shape()
            scale_dtype = self.op_input.input_dtypes[2]
        return {
            "GROUP_M": group_m,
            "GROUP_K": group_k,
            "GROUP_N": group_n,
            "SCALE_DTYPE": scale_dtype,
        }

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return self._dynamic_shape_for_group(sum(self._group_sizes()))

    @staticmethod
    def _accumulate_components(total: OperatorResult, current: OperatorResult):
        additive_fields = (
            "aic_cube_time",
            "aic_mte1_time",
            "aic_mte2_time",
            "aic_fixpipe_time",
            "aiv_vec_time",
            "aiv_mte2_time",
            "aiv_mte3_time",
            "aic_cycles",
            "aic_total_mkn",
            "aiv_cycles",
        )
        for name in additive_fields:
            setattr(total, name, getattr(total, name) + getattr(current, name))

        for path, size in current.data_transfer.items():
            total.data_transfer[path] = total.data_transfer.get(path, 0) + size
        for path, size in current.small_pkt_transfer.items():
            total.small_pkt_transfer[path] = total.small_pkt_transfer.get(path, 0) + size
        total.skipped_ops = list(dict.fromkeys(total.skipped_ops + current.skipped_ops))

    @staticmethod
    def _finalize_pipeline(total: OperatorResult):
        total.aic_time = max(
            total.aic_cube_time,
            total.aic_mte2_time,
            total.aic_fixpipe_time,
        )
        total.aiv_time = max(
            total.aiv_vec_time,
            total.aiv_mte2_time + total.aiv_mte3_time,
        )
        total.latency = max(total.aic_time, total.aiv_time)

    def run(self) -> OperatorResult:
        self._input_check()

        eval_config = self._set_eval_config()
        backend_config = BackendConfig(
            accelerator=self.op_input.accelerator,
            aic_core_num=self.op_input.aic_core_num,
            aiv_core_num=self.op_input.aiv_core_num,
            layout_format=self.op_input.layout_format,
            eval_config=eval_config,
        )
        enable_fit = self.op_input.param.enable_fit
        if enable_fit:
            self._adjust_coeff(backend_config)
        eval_config.set_default_fit_param()

        total = OperatorResult()
        for group_m in self._group_sizes():
            if group_m == 0:
                continue
            current = dsl_to_theo_sim(
                operator=self.operator_dsl,
                dynamic_shape=self._dynamic_shape_for_group(group_m),
                backend_config=backend_config,
            )
            self._accumulate_components(total, current)

        self._finalize_pipeline(total)
        if enable_fit:
            total = self._post_fit(backend_config, total)
        return total
