from core.common import BackendType, OpType, op_registry
from ops.theo.common._rc6.operator_base import RC6ExtraParam, RC6TheoreticalOperator


@op_registry.register(OpType.MoeDistributeDispatchV2, BackendType.THEO)
class TheoMoeDistributeDispatchV2(RC6TheoreticalOperator):
    """Frozen RC6 THEO Case-query backend for V2 dispatch."""

    extra_param_class = RC6ExtraParam
    rc6_operator = "dispatch"
    fusion_family = "V2"
