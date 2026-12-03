"""LayerNormV4SingleRead BF16/BF16 engineering model."""
import math
from core.arch.loader import load_arc_config
from core.arch.names import ArchFamily
from core.backend.planning.core_mapping import CoreBinding
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import BackendType, DType, MemLoc, OpType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from .dsl import layer_norm_v4_ascend_c


@op_registry.register(OpType.LayerNormV4AscendC, BackendType.ENG)
class EngLayerNormV4AscendC(EngineeringOperator):
    operator_dsl = layer_norm_v4_ascend_c
    costmodel_selection = CostModelSelection(suite=CostModelSuite.ASCEND_C_API, fallback_suite=None)

    def _values(self):
        data = self.op_input.input_dict or {}
        if data:
            dtype = data.get("dtype", DType.BF16)
            if not isinstance(dtype, DType):
                dtype = DType.from_str(str(dtype).upper())
            return int(data["rows"]), int(data["cols"]), dtype, float(data.get("epsilon", 1e-5))
        x = self.op_input.input_shapes[0]
        return x[0], x[1], self.op_input.input_dtypes[0], 1e-5

    def _input_check(self):
        if not self.op_input.input_dict:
            shapes = self.op_input.input_shapes
            if len(shapes) != 3 or len(shapes[0]) != 2:
                raise ValueError("LayerNormV4 expects X[R,N], gamma[N], beta[N]")
            if any(list(s) not in ([shapes[0][1]], [1, shapes[0][1]]) for s in shapes[1:]):
                raise ValueError("LayerNormV4 gamma/beta shape must match N")
            if any(d is not DType.BF16 for d in self.op_input.input_dtypes):
                raise ValueError("single-read requires BF16 X/gamma/beta")
        rows, cols, dtype, eps = self._values()
        if rows <= 0 or cols not in (1024, 4096) or dtype is not DType.BF16:
            raise ValueError("LayerNormV4 single-read requires R>0, N=1024/4096, BF16 X/gamma/beta")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon must be finite and positive")
        if load_arc_config(self.op_input.target).arch_family is not ArchFamily.A2_A3:
            raise ValueError("LayerNormV4AscendC requires A2/A3 hardware")
        if self.op_input.output_shapes and [list(s) for s in self.op_input.output_shapes] not in ([[rows, cols], [rows], [rows]], [[rows, cols], [rows, 1], [rows, 1]]):
            raise ValueError("outputs must be Y[R,N], mean/rstd[R] (or [R,1])")

        if self.op_input.output_dtypes and self.op_input.output_dtypes != [DType.BF16, DType.FP32, DType.FP32]:
            raise ValueError("outputs require BF16 Y and FP32 mean/rstd")

    @property
    def tiling_summary(self):
        rows, cols, _, _ = self._values()
        arc = load_arc_config(self.op_input.target)
        cores = int(arc.core_config.vec_core_num)
        row_max = (int(arc.local_mem[MemLoc.UB]) - 8 * 32) // 4 // 2
        nrow = 1 if rows <= cores else min(32, row_max // cols)
        blocks = min(rows, cores)
        block_count, tail_rows = divmod(rows, nrow)
        loops, tail_loop = divmod(block_count, blocks)
        return dict(n_row=nrow, num_blocks=blocks, loop_count=loops, tail_loop=tail_loop,
                    tail_n_row=tail_rows, tile_length=nrow * cols, row_align=cols,
                    branch="LayerNormV4SingleRead", input_dtype="BF16", compute_dtype="FP32")

    def _dynamic_shape_assign(self):
        rows, cols, _, eps = self._values()
        t = self.tiling_summary
        return dict(R=rows, N=cols, EPS=eps, COEF=1.0 / cols, NR=t["n_row"],
                    BLOCKS=t["num_blocks"], LOOPS=t["loop_count"], TL=t["tail_loop"],
                    TR=t["tail_n_row"], BF16=DType.BF16, F32=DType.FP32)

    @property
    def core_mapping(self):
        def single_read_mapping(ctx):
            core = int(ctx.index[0])
            return CoreBinding(cv_group=core // ctx.aiv_lanes_per_group, lane=core % ctx.aiv_lanes_per_group)
        return single_read_mapping

    def _set_eval_config(self):
        config = super()._set_eval_config()
        config.enable_vector_chain_model = True
        return config
