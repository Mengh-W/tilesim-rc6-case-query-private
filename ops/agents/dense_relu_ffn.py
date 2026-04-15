"""
Dense ReLU FFN (Feed-Forward Network) operator — tilesim DSL implementation.

3-stage pipeline within a single MIX Task:
  Stage 1 (AIC): MatMul x @ W1 → hidden  [tokens, hidden] x [hidden, intermediate] → [tokens, intermediate]
  Stage 2 (AIV): ReLU(hidden)             in-place activation
  Stage 3 (AIC): MatMul hidden @ W2 → out [tokens, intermediate] x [intermediate, output] → [tokens, output]

AIC → AIV synchronization via set_flag / wait_flag.

Reference: pto-kernels/python/pto_kernels/ops/ffn/common.py (DenseReluFfnPipelineWrapper)
"""
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType, CoreUnit
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

# Dynamic symbols — assigned at runtime via _dynamic_shape_assign
TOKENS, HIDDEN, INTERMEDIATE, OUTPUT = T.define_symbol(4)
C_DTYPE = T.define_symbol(1)

# Tiling parameters (passed via extra_param.tuning_candidates)
TM1, TN1, TK1 = T.define_symbol(3)   # Stage1 matmul tiling: [tokens, intermediate, hidden]
TM2, TN2, TK2 = T.define_symbol(3)   # Stage3 matmul tiling: [tokens, output, intermediate]


def dense_relu_ffn(
        x: Tensor(shape=[TOKENS, HIDDEN], dtype=C_DTYPE, mem_loc=MemLoc.GM),
        w1: Tensor(shape=[HIDDEN, INTERMEDIATE], dtype=C_DTYPE, mem_loc=MemLoc.GM),
        w2: Tensor(shape=[INTERMEDIATE, OUTPUT], dtype=C_DTYPE, mem_loc=MemLoc.GM),
        out: Tensor(shape=[TOKENS, OUTPUT], dtype=C_DTYPE, mem_loc=MemLoc.GM),

        # Stage1 tiling
        tm1=TM1, tn1=TN1, tk1=TK1,
        # Stage3 tiling
        tm2=TM2, tn2=TN2, tk2=TK2,
):
    """
    Dense ReLU FFN: out = ReLU(x @ W1) @ W2

    Single MIX Task split along the token dimension.
    Each token-slice independently runs the 3-stage pipeline.
    """
    # Tiling counts
    token_tiles = T.ceil(TOKENS / tm1)

    with T.Task(name="ffn_task", range=[token_tiles]) as ([i]):
        # ===== Token slice offsets =====
        t_start = i * tm1
        t_end = T.min((i + 1) * tm1, TOKENS)
        t_size = t_end - t_start

        # For Stage3, the token tile size may differ (tm2 vs tm1).
        # Here we keep tm1 == tm2 for simplicity; the optimizer controls this.
        t_end_out = T.min((i + 1) * tm2, TOKENS)
        t_size_out = t_end_out - t_start

        # ===== Workspace in GM for intermediate activation =====
        hidden_gm = Tensor(shape=[t_size, INTERMEDIATE], dtype=C_DTYPE, mem_loc=MemLoc.GM)

        k1_tiles = T.ceil(HIDDEN / tk1)

        ########################################
        # Stage 1: MatMul  x[tile] @ W1 → hidden_gm
        ########################################
        n1_tiles = T.ceil(INTERMEDIATE / tn1)
        for n1_idx in range(n1_tiles):
            n1_start = n1_idx * tn1
            n1_end = T.min((n1_idx + 1) * tn1, INTERMEDIATE)
            n1_size = n1_end - n1_start

            out_l0c = Tensor(shape=[t_size, n1_size], dtype=C_DTYPE, mem_loc=MemLoc.L0C)

            for k1_idx in range(k1_tiles):
                k1_start = k1_idx * tk1
                k1_end = T.min((k1_idx + 1) * tk1, HIDDEN)
                k1_size = k1_end - k1_start

                # Load A tile: x[t_start:t_end, k_start:k_end]
                a_l1 = Tensor(shape=[t_size, k1_size], dtype=C_DTYPE, mem_loc=MemLoc.L1)
                T.TileOp.copy(a_l1, x[t_start:t_end, k1_start:k1_end])

                # Load B tile: w1[k_start:k_end, n_start:n_end]
                b_l1 = Tensor(shape=[k1_size, n1_size], dtype=C_DTYPE, mem_loc=MemLoc.L1)
                T.TileOp.copy(b_l1, w1[k1_start:k1_end, n1_start:n1_end])

                # L1 → L0
                a_l0 = Tensor(shape=[t_size, k1_size], dtype=C_DTYPE, mem_loc=MemLoc.L0A)
                T.TileOp.copy(a_l0, a_l1)
                b_l0 = Tensor(shape=[k1_size, n1_size], dtype=C_DTYPE, mem_loc=MemLoc.L0B)
                T.TileOp.copy(b_l0, b_l1)

                # MatMul accumulate
                T.TileOp.mmad(out_l0c, a_l0, b_l0)

            # L0C → GM (via FIXPIPE)
            T.TileOp.copy(hidden_gm[t_start - t_start:t_end - t_start, n1_start:n1_end], out_l0c)

        # Signal: Stage1 (AIC) done, wake Stage2 (AIV)
        T.TileOp.set_flag(config={
            "flag_id": T.str_con('ffn_relu_', i),
            "src_unit": CoreUnit.AIC_FIXPIPE,
            "dst_unit": CoreUnit.AIV_MTE2,
        })

        ########################################
        # Stage 2: ReLU(hidden_gm) in-place
        ########################################
        T.TileOp.wait_flag(config={
            "flag_id": T.str_con('ffn_relu_', i),
            "src_unit": CoreUnit.AIC_FIXPIPE,
            "dst_unit": CoreUnit.AIV_MTE2,
        })

        hidden_ub = Tensor(shape=[t_size, INTERMEDIATE], dtype=C_DTYPE, mem_loc=MemLoc.UB)
        T.TileOp.copy(hidden_ub, hidden_gm[0:t_size, 0:INTERMEDIATE])
        T.TileOp.relu(hidden_ub, hidden_ub)
        T.TileOp.copy(hidden_gm[0:t_size, 0:INTERMEDIATE], hidden_ub)

        # Signal: Stage2 (AIV) done, wake Stage3 (AIC)
        T.TileOp.set_flag(config={
            "flag_id": T.str_con('ffn_mm2_', i),
            "src_unit": CoreUnit.AIV_MTE3,
            "dst_unit": CoreUnit.AIC_MTE2,
        })

        ########################################
        # Stage 3: MatMul  hidden_gm @ W2 → out
        ########################################
        T.TileOp.wait_flag(config={
            "flag_id": T.str_con('ffn_mm2_', i),
            "src_unit": CoreUnit.AIV_MTE3,
            "dst_unit": CoreUnit.AIC_MTE2,
        })

        k2_tiles = T.ceil(INTERMEDIATE / tk2)
        n2_tiles = T.ceil(OUTPUT / tn2)

        for n2_idx in range(n2_tiles):
            n2_start = n2_idx * tn2
            n2_end = T.min((n2_idx + 1) * tn2, OUTPUT)
            n2_size = n2_end - n2_start

            out_l0c = Tensor(shape=[t_size, n2_size], dtype=C_DTYPE, mem_loc=MemLoc.L0C)

            for k2_idx in range(k2_tiles):
                k2_start = k2_idx * tk2
                k2_end = T.min((k2_idx + 1) * tk2, INTERMEDIATE)
                k2_size = k2_end - k2_start

                # Load A tile: hidden_gm[0:t_size, k_start:k_end]
                a_l1 = Tensor(shape=[t_size, k2_size], dtype=C_DTYPE, mem_loc=MemLoc.L1)
                T.TileOp.copy(a_l1, hidden_gm[0:t_size, k2_start:k2_end])

                # Load B tile: w2[k_start:k_end, n_start:n_end]
                b_l1 = Tensor(shape=[k2_size, n2_size], dtype=C_DTYPE, mem_loc=MemLoc.L1)
                T.TileOp.copy(b_l1, w2[k2_start:k2_end, n2_start:n2_end])

                # L1 → L0
                a_l0 = Tensor(shape=[t_size, k2_size], dtype=C_DTYPE, mem_loc=MemLoc.L0A)
                T.TileOp.copy(a_l0, a_l1)
                b_l0 = Tensor(shape=[k2_size, n2_size], dtype=C_DTYPE, mem_loc=MemLoc.L0B)
                T.TileOp.copy(b_l0, b_l1)

                # MatMul accumulate
                T.TileOp.mmad(out_l0c, a_l0, b_l0)

            # L0C → GM output
            T.TileOp.copy(out[t_start:t_end_out, n2_start:n2_end], out_l0c)


@op_registry.register(OpType.AddMM, BackendType.ENG)
class EngDenseReluFfn(EngineeringOperator):
    """
    Engineering model for Dense ReLU FFN: out = ReLU(x @ W1) @ W2

    Uses OpType.AddMM as the registered type (MIX core, closest semantic match).
    """

    @property
    def operator_dsl(self):
        return dense_relu_ffn

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required = {'tokens', 'hidden', 'intermediate', 'output', 'dtype'}
            for key in required:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngDenseReluFfn.op_name}]: input_dict must have key {key}"
                    )

    def _set_optim_config(self) -> OptimConfig:
        task_index_configs = {
            "ffn_task": [
                TaskIndexConfig(
                    index_name="i",
                    seq_num=0,
                    split_core_stride=1,
                    enable_swizzle=False,
                )
            ]
        }
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=self.op_input.param.tuning_candidates,
            task_index_config=task_index_configs,
        )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            tokens = input_dict['tokens']
            hidden = input_dict['hidden']
            intermediate = input_dict['intermediate']
            output = input_dict['output']
            dtype = DType.from_str(input_dict['dtype'])
        else:
            # Fallback: infer from input tensor shapes
            # x: [tokens, hidden], w1: [hidden, intermediate], w2: [intermediate, output]
            input_shapes = self.op_input.input_shapes
            tokens = input_shapes[0][0]
            hidden = input_shapes[0][1]
            intermediate = input_shapes[1][1]
            output = input_shapes[2][1]
            dtype = self.op_input.input_dtypes[0]

        return {
            "TOKENS": tokens,
            "HIDDEN": hidden,
            "INTERMEDIATE": intermediate,
            "OUTPUT": output,
            "C_DTYPE": dtype,
        }
