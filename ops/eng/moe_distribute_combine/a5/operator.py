"""SGLang DeepEP V2 Combine A5 source-DSL mixin.

The registered V2 Combine EngineeringOperator is shared with the existing
A2/A3 implementation; it selects this source-derived A5 branch when the input
contract identifies a V2 A5 fusion case.
"""
from ops.eng._moe_distribute_fusion.a5.operator_base import SourceA5FusionEngineeringMixin


class MoeDistributeCombineV2A5Mixin(SourceA5FusionEngineeringMixin):
    fusion_family = "V2"
    fusion_operator = "combine"
