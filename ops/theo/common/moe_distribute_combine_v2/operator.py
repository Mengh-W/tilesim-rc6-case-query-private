from core.common import BackendType, OpType, op_registry
from ops.theo.common.computer_comm_fuse_model.operator_base import ComputerCommFuseModelExtraParam, ComputerCommFuseModelOperator
from ops.eng.moe_distribute_combine.a5.dsl import v2_low_latency_combine_a5


@op_registry.register(OpType.MoeDistributeCombineV2, BackendType.THEO)
class TheoMoeDistributeCombineV2(ComputerCommFuseModelOperator):
    """Frozen Computer-Comm-Fuse-Model THEO Case-query backend for V2 combine."""

    extra_param_class = ComputerCommFuseModelExtraParam
    fusion_operator = "combine"
    fusion_family = "V2"
    operator_dsl = v2_low_latency_combine_a5
