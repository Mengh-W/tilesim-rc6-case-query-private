# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common import MemLoc, DType, OpType, BackendType
from core.common import op_registry
from core.common.backend_config import OptimType, OptimConfig, TaskIndexConfig
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

B, S1, S2, N, D1, D2, C_TYPE, V_TYPE = T.define_symbol(8)


def fused_infer_attention(
    q: Tensor(shape=[S1, D1], dtype=C_TYPE, mem_loc=MemLoc.GM),
    k: Tensor(shape=[D1, S2], dtype=C_TYPE, mem_loc=MemLoc.GM),
    v: Tensor(shape=[S2, D2], dtype=C_TYPE, mem_loc=MemLoc.GM),
    o: Tensor(shape=[S1, D2], dtype=C_TYPE, mem_loc=MemLoc.GM),
    t_s1c=None,
    t_s1v=None,
    t_s2c=None,
    t_s2v=None,
    n_s2=None,
):
    t_s2_trans = n_s2 * t_s1c

    workspace_s = Tensor(shape=[t_s1c, t_s2_trans], dtype=V_TYPE, mem_loc=MemLoc.GM)
    workspace_p = Tensor(shape=[t_s1c, t_s2_trans], dtype=V_TYPE, mem_loc=MemLoc.GM)
    workspace_o = Tensor(shape=[t_s1c, D2], dtype=V_TYPE, mem_loc=MemLoc.GM)

    workspace_ub_m = Tensor(shape=[t_s1v, 8], dtype=V_TYPE, mem_loc=MemLoc.UB)
    workspace_ub_l = Tensor(shape=[t_s1v, 8], dtype=V_TYPE, mem_loc=MemLoc.UB)
    workspace_ub_o = Tensor(shape=[t_s1v, D2], dtype=V_TYPE, mem_loc=MemLoc.UB)

    s1_tiles_c = T.ceil(S1 / t_s1c)
    s2_tiles_c = T.ceil(S2 / t_s2c)

    with T.Task(name="qk", range=[s1_tiles_c, s2_tiles_c]) as ([i, j]):
        q_tile_l1 = Tensor(shape=[t_s1c, t_s2c], dtype=C_TYPE, mem_loc=MemLoc.L1)
        k_tile_l1 = Tensor(shape=[t_s2c, t_s1c], dtype=C_TYPE, mem_loc=MemLoc.L1)
        s_tile_l0c = Tensor(shape=[t_s1c, t_s2c], dtype=V_TYPE, mem_loc=MemLoc.L0C)

        s_tile = workspace_s.view([t_s1c, t_s2c])

        T.TileOp.copy(q_tile_l1, q[i * t_s1c : T.min((i + 1) * t_s1c, S1), :])
        T.TileOp.copy(k_tile_l1, k[:, j * t_s2c : T.min((j + 1) * t_s2c, S2)])
        T.TileOp.gemm(s_tile_l0c, q_tile_l1, k_tile_l1)
        T.TileOp.copy(s_tile, s_tile_l0c)

    s1_tiles_v = T.ceil(S1 / t_s1v)
    s2_tiles_v = T.ceil(S2 / t_s2v)
    with T.Task(name="softmax", range=[s1_tiles_v, s2_tiles_v]) as ([i, j]):
        s_tile = workspace_s.view([t_s1v, t_s2v])
        s_tile_ub = Tensor(shape=[t_s1v, t_s2v], dtype=V_TYPE, mem_loc=MemLoc.UB)
        p_tile = workspace_p.view([t_s1v, t_s2v])

        T.TileOp.copy(s_tile_ub, s_tile)

        row_max = Tensor(shape=[t_s1v, 1], dtype=V_TYPE, mem_loc=MemLoc.UB)
        cur_m = Tensor(shape=[t_s1v, 8], dtype=V_TYPE, mem_loc=MemLoc.UB)
        T.TileOp.reduce_max(row_max, s_tile_ub, axis=1)
        T.TileOp.broadcast(cur_m, row_max, axis=1)

        T.TileOp.sub(s_tile_ub, s_tile_ub, cur_m)
        T.TileOp.exp(s_tile_ub, s_tile_ub)
        cur_l_reduce = Tensor(shape=[t_s1v, 1], dtype=V_TYPE, mem_loc=MemLoc.UB)
        T.TileOp.reduce_sum(cur_l_reduce, s_tile_ub, axis=1)
        T.TileOp.broadcast(workspace_ub_l, cur_l_reduce, axis=1)

        T.TileOp.copy(p_tile, s_tile_ub)

    with T.Task(name="pv", range=[s1_tiles_c, s2_tiles_c]) as ([i, j]):
        p_tile = workspace_p.view([t_s1c, t_s2c])
        p_tile_l1 = Tensor(shape=[t_s1c, t_s2c], dtype=C_TYPE, mem_loc=MemLoc.L1)
        v_tile_l1 = Tensor(shape=[t_s2c, D2], dtype=C_TYPE, mem_loc=MemLoc.L1)
        o_tile_l0c = Tensor(shape=[t_s1c, D2], dtype=V_TYPE, mem_loc=MemLoc.L0C)

        T.TileOp.copy(p_tile_l1, p_tile)
        T.TileOp.copy(v_tile_l1, v[i * t_s2c : T.min((i + 1) * t_s1c, S2), :])
        T.TileOp.gemm(o_tile_l0c, p_tile_l1, v_tile_l1)
        T.TileOp.copy(workspace_o, o_tile_l0c)

    s2_tiles_update = T.ceil(S2 / t_s2_trans)
    with T.Task(name="update", range=[s1_tiles_v, s2_tiles_update]) as ([i, j]):
        cur_o = Tensor(shape=[t_s1v, D2], dtype=V_TYPE, mem_loc=MemLoc.UB)
        T.TileOp.copy(cur_o, workspace_o[0:t_s1v, :])
        if j > 0:
            T.TileOp.mul(workspace_ub_o, workspace_ub_o, workspace_ub_l)
            T.TileOp.add(workspace_ub_o, cur_o, workspace_ub_o)
            if j == s2_tiles_v - 1:
                T.TileOp.div(workspace_ub_o, workspace_ub_o, workspace_ub_l)
                T.TileOp.copy(
                    o[i * t_s1v : T.min((i + 1) * t_s1v, S1), :], workspace_ub_o
                )


@op_registry.register(OpType.FusedInferAttentionScore, BackendType.ENG)
class EngFusedInferAttention(EngineeringOperator):
    @property
    def operator_dsl(self):
        return fused_infer_attention

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"b", "n1", "s1", "s2", "d1", "d2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngFusedInferAttention.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 4:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: inputs len must be 4"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: outputs len must be 1"
            )

        if input_shapes[0][0] != output_shapes[0][0]:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: S1 must be equal"
            )
        if input_shapes[1][1] != input_shapes[2][0]:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: S2 must be equal"
            )

    def _set_optim_config(self) -> OptimConfig:
        default_tuning_candidates = [
            {
                "t_s1c": 256,
                "t_s1v": 128,
                "t_d1": 128,
                "t_d2": 128,
                "t_dv": 128,
                "t_s2c": 128,
                "t_s2v": 128,
                "n_s2": 4,
            }
        ]
        tuning_candidates = (
            self.op_input.param.tuning_candidates or default_tuning_candidates
        )
        task_index_configs = {
            task_name: [
                TaskIndexConfig(
                    index_name="i",
                    seq_num=0,
                    split_core_stride=1,
                    enable_swizzle=False,
                )
            ]
            for task_name in ("qk", "softmax", "pv", "update")
        }

        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=tuning_candidates,
            task_index_config=task_index_configs,
        )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            b = int(input_dict["b"])
            n1 = int(input_dict["n1"])
            s1 = int(input_dict["s1"])
            s2 = int(input_dict["s2"])
            d1 = int(input_dict["d1"])
            d2 = int(input_dict["d2"])
            matmul_type = DType.from_str(input_dict["input_dtype"])
            vec_type = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            b, s1, n1, d1 = input_shapes[0]
            s2 = input_shapes[1][1]
            d2 = input_shapes[2][-1]

            matmul_type = input_dtypes[0]
            vec_type = DType.FP32

        return {
            "S1": s1 * b * n1,
            "S2": s2,
            "N": n1,
            "D1": d1,
            "D2": d2,
            "C_TYPE": matmul_type,
            "V_TYPE": vec_type,
        }
