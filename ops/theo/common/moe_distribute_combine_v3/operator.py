from core.common import BackendType, OpType, op_registry
from ops.theo.common.computer_comm_fuse_model.operator_base import ComputerCommFuseModelExtraParam, ComputerCommFuseModelOperator
from ops.eng.moe_distribute_combine_v3.a5.dsl import cann_v3_combine_a5_mte


@op_registry.register(OpType.MoeDistributeCombineV3, BackendType.THEO)
class TheoMoeDistributeCombineV3(ComputerCommFuseModelOperator):
    """Frozen Computer-Comm-Fuse-Model THEO Case-query backend for V3 combine."""

    extra_param_class = ComputerCommFuseModelExtraParam
    fusion_operator = "combine"
    fusion_family = "V3"
    operator_dsl = cann_v3_combine_a5_mte
