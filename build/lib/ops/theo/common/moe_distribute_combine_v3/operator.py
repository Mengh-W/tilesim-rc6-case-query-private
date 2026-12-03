from core.common import BackendType, OpType, op_registry
from ops.theo.common._rc6.operator_base import RC6ExtraParam, RC6TheoreticalOperator


@op_registry.register(OpType.MoeDistributeCombineV3, BackendType.THEO)
class TheoMoeDistributeCombineV3(RC6TheoreticalOperator):
    """Frozen RC6 THEO Case-query backend for V3 combine."""

    extra_param_class = RC6ExtraParam
    rc6_operator = "combine"
    fusion_family = "V3"
