"""SGLang DeepEP V2 Dispatch A5 EngineeringOperator wrapper."""
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng._moe_distribute_fusion.a5.operator_base import SourceA5FusionEngineeringMixin


class EngMoeDistributeDispatchV2A5(
    SourceA5FusionEngineeringMixin, EngineeringOperator
):
    # Experimental wrapper: deliberately not registered until native ENG validation.
    fusion_family = "V2"
    fusion_operator = "dispatch"
    _legacy_operator_dsl = None
