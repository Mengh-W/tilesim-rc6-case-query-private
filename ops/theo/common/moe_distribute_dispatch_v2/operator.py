from core.common import BackendType, OpType, op_registry
from ops.theo.common.computer_comm_fuse_model.operator_base import ComputerCommFuseModelExtraParam, ComputerCommFuseModelOperator


@op_registry.register(OpType.MoeDistributeDispatchV2, BackendType.THEO)
class TheoMoeDistributeDispatchV2(ComputerCommFuseModelOperator):
    """Frozen Computer-Comm-Fuse-Model THEO Case-query backend for V2 dispatch."""

    extra_param_class = ComputerCommFuseModelExtraParam
    fusion_operator = "dispatch"
    fusion_family = "V2"
