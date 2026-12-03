from core.common import BackendType, OpType, op_registry
from ops.theo.common.computer_comm_fuse_model.operator_base import ComputerCommFuseModelExtraParam, ComputerCommFuseModelOperator


@op_registry.register(OpType.MoeDistributeDispatchV3, BackendType.THEO)
class TheoMoeDistributeDispatchV3(ComputerCommFuseModelOperator):
    """Frozen Computer-Comm-Fuse-Model THEO Case-query backend for V3 dispatch."""

    extra_param_class = ComputerCommFuseModelExtraParam
    fusion_operator = "dispatch"
    fusion_family = "V3"
