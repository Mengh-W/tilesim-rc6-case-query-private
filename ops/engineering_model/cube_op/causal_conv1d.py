# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

B, D_in, D_out, L, kernel_size, input_dtype, output_dtype, tb, tl, tm, tn, tk = (
    T.define_symbol(12)
)


def causal_conv1d(
    x: Tensor(shape=[B, D_in, L], dtype=input_dtype, mem_loc=MemLoc.GM),
    weight: Tensor(
        shape=[D_out, D_in, kernel_size], dtype=input_dtype, mem_loc=MemLoc.GM
    ),
    output: Tensor(shape=[B, D_out, L], dtype=output_dtype, mem_loc=MemLoc.GM),
):
    """
    CausalConv1D 算子 DSL 实现

    输入:
        x: [B, D_in, L] 形状的输入张量，数据类型为 input_dtype，存储位置为 GM
        weight: [D_out, D_in, kernel_size] 形状的卷积核张量，数据类型为 input_dtype，存储位置为 GM
    输出:
        output: [B, D_out, L] 形状的输出张量，数据类型为 output_dtype，存储位置为 GM
    For position l, the causal window looks at positions [l-k+1, l] (clipped to [0, l])
    """
    b_tiles = T.ceil(B / tb)
    l_tiles = T.ceil(L / tl)

    with T.Task(name="causal_conv1d_mmad", range=[b_tiles, l_tiles]) as (
        [b_idx, l_idx]
    ):
        weight_l1 = Tensor(
            shape=[D_out, D_in, kernel_size], dtype=input_dtype, mem_loc=MemLoc.L1
        )
        T.TileOp.copy(weight_l1, weight)
        b_start = b_idx * tb
        b_end = T.min((b_idx + 1) * tb, B)
        b_len = b_end - b_start

        l_start = l_idx * tl
        l_end = T.min((l_idx + 1) * tl, L)
        l_len = l_end - l_start

        causal_window = T.min(kernel_size, l_end)
        x_load_start = l_end - causal_window

        x_tile_l1 = Tensor(
            shape=[b_len, D_in, kernel_size], dtype=input_dtype, mem_loc=MemLoc.L1
        )
        T.TileOp.copy(x_tile_l1, x[b_start:b_end, :, x_load_start:l_end])

        kL1 = D_in * kernel_size
        nL1 = D_out

        x_flat_l0a = Tensor(shape=[b_len, kL1], dtype=input_dtype, mem_loc=MemLoc.L0A)
        weight_flat_l0b = Tensor(
            shape=[kL1, nL1], dtype=input_dtype, mem_loc=MemLoc.L0B
        )

        T.TileOp.copy(x_flat_l0a, x_tile_l1)
        T.TileOp.copy(weight_flat_l0b, weight_l1)

        output_l0c = Tensor(shape=[b_len, nL1], dtype=output_dtype, mem_loc=MemLoc.L0C)
        T.TileOp.mmad(output_l0c, x_flat_l0a, weight_flat_l0b)

        output_l1 = Tensor(
            shape=[b_len, D_out, l_len], dtype=output_dtype, mem_loc=MemLoc.L1
        )
        T.TileOp.copy(output_l1, output_l0c)

        T.TileOp.copy(output[b_start:b_end, :, l_start:l_end], output_l1)


@op_registry.register(OpType.Conv2D, BackendType.ENG)
class EngCausalConv1d(EngineeringOperator):

    @property
    def operator_dsl(self):
        return causal_conv1d

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_dynamic_shape = {
                "b",
                "d_in",
                "d_out",
                "l",
                "kernel_size",
                "input_dtype",
                "output_dtype",
            }
            for key in required_dynamic_shape:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngCausalConv1d.op_name}]: input_dict must have key {key}"
                    )
        else:
            input_shapes = self.op_input.input_shapes
            output_shapes = self.op_input.output_shapes

            if len(input_shapes) != 2:
                raise ValueError(
                    f"[EngOp.{EngCausalConv1d.op_name}]: inputs len must be 2"
                )
            if len(output_shapes) != 1:
                raise ValueError(
                    f"[EngOp.{EngCausalConv1d.op_name}]: outputs len must be 1"
                )

            B, D_in, L = input_shapes[0]
            D_out, D_in_w, kernel_size = input_shapes[1]

            if D_in != D_in_w:
                raise ValueError(
                    f"[EngOp.{EngCausalConv1d.op_name}]: D_in of input and weight must be equal"
                )

    def _set_optim_config(self) -> OptimConfig:
        task_index_configs = {
            "causal_conv1d_mmad": [
                TaskIndexConfig(
                    index_name="b_idx",
                    seq_num=0,
                    split_core_stride=-1,
                    enable_swizzle=False,
                ),
                TaskIndexConfig(
                    index_name="l_idx",
                    seq_num=1,
                    split_core_stride=1,
                    enable_swizzle=True,
                ),
            ]
        }

        optim_config = OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=self.op_input.param.tuning_candidates,
            task_index_config=task_index_configs,
        )
        return optim_config

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            B = int(input_dict["b"])
            D_in = int(input_dict["d_in"])
            D_out = int(input_dict["d_out"])
            L = int(input_dict["l"])
            kernel_size = int(input_dict["kernel_size"])
            input_dtype_val = DType.from_str(input_dict["input_dtype"])
            output_dtype_val = DType.from_str(input_dict["output_dtype"])
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            B, D_in, L = input_shapes[0]
            D_out, D_in_w, kernel_size = input_shapes[1]
            input_dtype_val = input_dtypes[0]
            output_dtype_val = self.op_input.output_dtypes[0]

            extra_param = getattr(self.op_input, "extra_param", {})
            if isinstance(extra_param, dict):
                candidate = extra_param.get("tuning_candidates", [{}])[0]
                tb = candidate.get("tb", B // 4)
                tl = candidate.get("tl", L // 4)
            else:
                tb, tl = max(1, B // 4), max(1, L // 4)

        dynamic_shape = {
            "B": B,
            "D_in": D_in,
            "D_out": D_out,
            "L": L,
            "kernel_size": kernel_size,
            "input_dtype": input_dtype_val,
            "output_dtype": output_dtype_val,
            "tb": tb,
            "tl": tl,
            "tm": 64,
            "tn": 32,
            "tk": 16,
        }

        return dynamic_shape


if __name__ == "__main__":
    input_shapes = [[4, 64, 256], [64, 64, 4]]
    output_shapes = [[4, 64, 256]]
    input_dtypes = [DType.FP16.name, DType.FP16.name]
    output_dtypes = [DType.FP16.name]
    accelerator = "../../../core/config/arc_config/910B1/910B1.yaml"

    conv_tuning = {
        "tb": 2,
        "tl": 64,
    }

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "accelerator": accelerator,
        "aic_core_num": 24,
        "extra_param": {
            "tuning_candidates": [conv_tuning],
        },
    }

    op_input_obj = EngCausalConv1d.op_input_convert(op_input)
    res = EngCausalConv1d(op_input_obj).run()

    res.print_format()
