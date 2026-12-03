from core.common import BackendType, OpType, op_registry
from ops.theo.common._rc6.operator_base import RC6ExtraParam, RC6TheoreticalOperator


@op_registry.register(OpType.MoeDistributeCombineV2, BackendType.THEO)
class TheoMoeDistributeCombineV2(RC6TheoreticalOperator):
    """Frozen RC6 THEO Case-query backend for V2 combine."""

    extra_param_class = RC6ExtraParam
    rc6_operator = "combine"
    fusion_family = "V2"
