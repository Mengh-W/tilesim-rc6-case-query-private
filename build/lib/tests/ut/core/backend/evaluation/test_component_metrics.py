import pytest
from core.backend.evaluation.component_metrics import summarize_aiv_lanes


def row(lane, vec=0, mte2=0, group=0, core="AIV"):
    return {"core_type": core, "cv_group": group, "lane": lane,
            "pipe_busy_us": {"vec": vec, "aiv_mte2": mte2}}


def test_asymmetric_lanes_use_max_per_component_after_local_sum():
    result = summarize_aiv_lanes([row(0, 3, 8), row(0, 2, 4), row(1, 11, 7)])
    assert result["lane_max_us"]["aiv_vec"] == 11
    assert result["lane_max_us"]["aiv_mte2"] == 12
    assert result["raw_sum_us"]["aiv_vec"] == 16
    assert result["raw_sum_us"]["aiv_mte2"] == 19
    assert result["complete"]


@pytest.mark.parametrize("rows,expected", [([], 0), ([row(0, 7)], 7),
    ([row(0, 7), row(1, 7)], 7), ([row(0, 7), row(1, 0)], 7),
    ([row(0, 7), row(0, 13, group=1)], 13)])
def test_parallel_instances_are_not_added_or_averaged(rows, expected):
    assert summarize_aiv_lanes(rows)["lane_max_us"]["aiv_vec"] == expected


def test_aic_work_is_not_charged_to_aiv():
    result = summarize_aiv_lanes([row(0, 7), row(None, 100, core="AIC")])
    assert result["raw_sum_us"]["aiv_vec"] == 7
    assert result["complete"]


def test_unassigned_work_is_preserved_and_marks_comparison_incomplete():
    result = summarize_aiv_lanes([row(0, 7), row(1, 11), row(None, 3)])
    assert result["lane_max_us"]["aiv_vec"] == 11
    assert result["raw_sum_us"]["aiv_vec"] == 21
    assert result["unassigned_us"]["aiv_vec"] == 3
    assert result["incomplete_components"] == ["aiv_vec"]
    assert not result["complete"]


def test_scalar_and_vector_alias_are_supported_without_mutating_input():
    rows = [{"core_type": "AIV", "cv_group": 0, "lane": 0,
             "pipe_busy_us": {"aiv_vec": 3, "aiv_scalar": 4, "aiv_mte3": 6}}]
    assert summarize_aiv_lanes(rows)["lane_max_us"] == {
        "aiv_vec": 3, "aiv_scalar": 4, "aiv_mte2": 0, "aiv_mte3": 6}
    assert rows[0]["pipe_busy_us"] == {"aiv_vec": 3, "aiv_scalar": 4, "aiv_mte3": 6}
