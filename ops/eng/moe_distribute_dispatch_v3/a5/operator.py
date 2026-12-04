"""CANN V3 Dispatch A5 MTE EngineeringOperator wrapper."""
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng._moe_distribute_fusion.a5.operator_base import SourceA5FusionEngineeringMixin


class EngMoeDistributeDispatchV3A5(
    SourceA5FusionEngineeringMixin, EngineeringOperator
):
    # Experimental wrapper: deliberately not registered until native ENG validation.
    fusion_family = "V3"
    fusion_operator = "dispatch"
    _legacy_operator_dsl = None
