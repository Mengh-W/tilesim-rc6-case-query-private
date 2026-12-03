import pytest

from core.backend.planning import (
    AxisMapping,
    CoreBinding,
    LinearIndexMapping,
    MappingContext,
    RoundRobinMapping,
    Swizzle2DMapping,
    by_index,
    build_mapping,
    build_policy,
)


def _ctx(core_type="AIC", index=(0,), names=("i",), ordinal=0, ranges=(4,), cv_groups=2, lanes=2):
    return MappingContext(
        task_name="task",
        core_type=core_type,
        index_names=names,
        index=index,
        ordinal=ordinal,
        ranges=ranges,
        cv_group_num=cv_groups,
        aiv_lanes_per_group=lanes,
    )


def test_round_robin_mapping_keeps_aic_default_behavior():
    mapping = RoundRobinMapping()

    assert mapping(_ctx(core_type="AIC", ordinal=0)).cv_group == 0
    assert mapping(_ctx(core_type="AIC", ordinal=1)).cv_group == 1
    assert mapping(_ctx(core_type="AIC", ordinal=2)).cv_group == 0


def test_round_robin_mapping_keeps_aiv_lane_name_behavior():
    mapping = RoundRobinMapping()
    ctx = _ctx(core_type="AIV", index=(3, 1), names=("bid", "lane"), ordinal=7, ranges=(4, 2), cv_groups=2)

    binding = mapping(ctx)

    assert binding.cv_group == 1
    assert binding.lane == 1


def test_by_index_wraps_user_core_id_function():
    mapping = by_index(lambda i, j: i * 4 + j, name="ij_map")
    ctx = _ctx(core_type="AIC", index=(1, 2), names=("i", "j"), ranges=(4, 4), cv_groups=3)

    assert mapping(ctx) == CoreBinding(cv_group=0)
    assert mapping.__name__ == "ij_map"


def test_by_index_accepts_explicit_binding_and_validates_lane():
    mapping = by_index(lambda i: CoreBinding(cv_group=i, lane=1))

    assert mapping(_ctx(core_type="AIV", index=(0,), names=("i",), cv_groups=2, lanes=2)) == CoreBinding(cv_group=0, lane=1)

    invalid = by_index(lambda i: CoreBinding(cv_group=0, lane=2))
    with pytest.raises(ValueError, match="exceeds aiv_lanes_per_group"):
        invalid(_ctx(core_type="AIV", index=(0,), names=("i",), lanes=2))


def test_linear_index_mapping_uses_index_order():
    ctx = _ctx(core_type="AIC", index=(1, 2), names=("i", "j"), ranges=(4, 4), cv_groups=5)

    assert LinearIndexMapping()(ctx).cv_group == 1
    assert LinearIndexMapping(index_order=("j", "i"))(ctx).cv_group == 4


def test_swizzle_2d_mapping_supports_row_and_col_panel():
    ctx = _ctx(core_type="AIC", index=(1, 2), names=("i", "j"), ranges=(4, 4), cv_groups=8)

    assert Swizzle2DMapping(panel=2, direction="row")(ctx).cv_group == 5
    assert Swizzle2DMapping(panel=2, direction="col")(ctx).cv_group == 2


def test_axis_mapping_is_explicit_and_buildable_by_name():
    ctx = _ctx(core_type="AIV", index=(3, 1), names=("bid", "lane"), ordinal=7, ranges=(4, 2), cv_groups=2)
    mapping = build_mapping({"name": "axis", "params": {"cv_group_dim": "bid", "lane_dim": "lane"}})
    assert isinstance(mapping, AxisMapping)
    assert mapping(ctx) == CoreBinding(cv_group=1, lane=1)


def test_policy_uses_the_same_config_construction_shape_as_mapping():
    policy = build_policy({"name": "lexicographic", "params": {}})

    assert policy.__class__.__name__ == "LexicographicPolicy"
