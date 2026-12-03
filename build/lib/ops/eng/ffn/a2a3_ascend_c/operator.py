"""FFNBase::ProcessNormal, one nonquantized FP16 expert, Gelu, no bias."""
from core.arch.loader import load_arc_config
from core.arch.names import ArchFamily
from core.backend.planning.core_mapping import CoreBinding
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from .dsl import ffn_ascend_c
from .tiling import make_tiling


@op_registry.register(OpType.FfnAscendC, BackendType.ENG)
class EngFfnAscendC(EngineeringOperator):
    operator_dsl = ffn_ascend_c
    costmodel_selection = CostModelSelection(suite=CostModelSuite.ASCEND_C_API, fallback_suite=None)

    def _values(self):
        data = self.op_input.input_dict or {}
        if data:
            dtype = data.get("dtype", DType.FP16)
            if not isinstance(dtype, DType):
                dtype = DType.from_str(str(dtype).upper())
            return int(data["m"]), int(data["hidden"]), int(data["intermediate"]), dtype
        x, w1, w2 = self.op_input.input_shapes
        return x[0], x[1], w1[1], self.op_input.input_dtypes[0]

    def _input_check(self):
        data = self.op_input.input_dict or {}
        if not data:
            shapes = self.op_input.input_shapes
            if len(shapes) != 3 or any(len(s) != 2 for s in shapes):
                raise ValueError("FFN expects X[M,H], W1[H,I], W2[I,H]")
            if shapes[1][0] != shapes[0][1] or list(shapes[2]) != [shapes[1][1], shapes[0][1]]:
                raise ValueError("FFN X/W1/W2 dimensions disagree")
            if any(d is not DType.FP16 for d in self.op_input.input_dtypes):
                raise ValueError("FFN performance branch requires FP16 inputs")
        m, h, i, dtype = self._values()
        if m <= 0 or min(h, i) < 256 or h % 256 or i % 256:
            raise ValueError("FFN requires M>0 and H/I positive multiples of 256")
        if dtype is not DType.FP16 or str(data.get("activation", "gelu")).lower() != "gelu":
            raise ValueError("FFNAscendC implements FP16 Gelu performance branch")
        if data.get("bias", False) or data.get("expert_num", 1) != 1 or data.get("inner_precise", 1) != 1:
            raise ValueError("FFNAscendC requires no bias, expert_num=1, inner_precise=1")
        if load_arc_config(self.op_input.target).arch_family is not ArchFamily.A2_A3:
            raise ValueError("FFNAscendC requires A2/A3 hardware")
        if self.op_input.output_shapes and self.op_input.output_shapes != [[m, h]]:
            raise ValueError("FFN output must be [M,H]")

        if self.tiling_summary["shift_mm2_tail"]:
            raise NotImplementedError("FFN MM2 overlapping tail writes require an explicit identical-write contract")
        if self.op_input.output_dtypes and self.op_input.output_dtypes != [DType.FP16]:
            raise ValueError("FFN output requires FP16")

    @property
    def tiling_summary(self):
        m, h, i, _ = self._values()
        return make_tiling(m, h, i, load_arc_config(self.op_input.target))

    def _dynamic_shape_assign(self):
        m, h, i, _ = self._values()
        t = self.tiling_summary
        a, b = t["mm1"], t["mm2"]
        return dict(M=m, H=h, I=i, BM=t["base_m"], BN=t["base_n"], BK=t["base_k"],
                    KA=t["step_ka"], KB=t["step_kb"], VM=t["vector_m"], TMP=t["tmp_bytes"], VN=t["vector_n"],
                    CONTIG=t["contiguous_activation"],
                    SM1=a["single_m"], SN1=a["single_n"], DN1=a["blocks_n"],
                    SM2=b["single_m"], SN2=b["single_n"], DN2=b["blocks_n"],
                    P1=a["blocks_m"] * a["blocks_n"], P2=b["blocks_m"] * b["blocks_n"],
                    F16=DType.FP16, F32=DType.FP32, U8=DType.UINT8)

    @property
    def core_mapping(self):
        def ffn_source_core(ctx):
            return CoreBinding(cv_group=int(ctx.index[0]), lane=0 if ctx.core_type == "AIV" else None)
        return ffn_source_core

    def _set_eval_config(self):
        config = super()._set_eval_config()
        config.enable_vector_chain_model = True
        return config
