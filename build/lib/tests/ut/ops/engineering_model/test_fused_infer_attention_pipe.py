"""FIA partial-O accumulation and GM ring reuse through the registered operator."""
import ast
from collections import defaultdict

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.fused_infer_attention.a2a3.operator import EngFusedInferAttention


def _operator(groups, **shape):
    args = dict(s1=65, s2=129, d1=32, d2=16, t_s1v=16, t_s2v=13,
                input_dtype="FP16", output_dtype="FP32")
    return EngFusedInferAttention(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=groups, aiv_core_num=2 * groups),
        input_dict={**args, **shape},
        param=OperatorExtraParam(l2_cache={"model": "sdcm", "on_unsupported": "error"})))


@pytest.mark.parametrize("groups", [1, 2])
def test_each_kv_tile_produces_one_o_partial_and_reuses_the_gm_ping_pong(groups):
    result = _operator(groups).run()
    assert result.tuning_result["l2_cache"]["status"] == "modeled"
    by_tile = defaultdict(list)
    by_slot = defaultdict(list)
    for event in result.trace:
        i, j = ast.literal_eval(event["subtask_id"].removeprefix(event["task_id"]))
        assert event["cv_group"] == i % groups
        by_tile[event["task_id"], i, j].append(event)
        if event["workspace"] in {"workspace_s", "workspace_p", "workspace_o"}:
            lane = i // groups % 2
            slot = 2 * lane + (i // (2 * groups) * 3 + j) % 2
            assert event["workspace_slot"] == slot
            by_slot[event["workspace"], event["cv_group"], slot].append(event)

    for i in range(3):
        for j in range(3):
            updates = by_tile["update", i, j]
            writes = [e for e in by_tile["pv", i, j] if e["workspace"] == "workspace_o"]
            reads = [e for e in updates if e["workspace"] == "workspace_o"]
            assert len(writes) == 1 and reads
            assert writes[0]["end"] <= min(e["start"] for e in reads)
            expected = min(32, 65 - 32 * i) * 16 * 4
            assert writes[0]["data_transfer"]["L0C_2_GM"] == expected
            assert sum(e["data_transfer"]["GM_2_UB"] for e in reads) == expected
            assert any(e["op"] == "add" for e in updates) == (j > 0)
            assert any(e["op"] == "div" for e in updates) == (j == 2)
            assert any("UB_2_GM" in e["data_transfer"] for e in updates) == (j == 2)

    # Group chunked writes and reads by query/KV tile before comparing
    # successive owners of the same physical workspace and slot.
    reuses = set()
    for (workspace, _, _), events in by_slot.items():
        owners = defaultdict(list)
        for e in events:
            owners[e["subtask_id"].removeprefix(e["task_id"])].append(e)
        ordered = sorted(owners.values(), key=lambda evs: min(e["start"] for e in evs))
        for previous, current in zip(ordered, ordered[1:]):
            assert max(e["end"] for e in previous) <= min(e["start"] for e in current)
            reuses.add(workspace)
    assert reuses == {"workspace_s", "workspace_p", "workspace_o"}


def test_explicit_n_s2_must_match_pv_grid():
    with pytest.raises(ValueError, match="actual number of KV tiles"):
        _operator(1, n_s2=1).run()


def test_softmax_recurrence_prevents_a_later_qk_from_taking_the_first_score_slot(monkeypatch):
    class PreferLaterTile:
        def choose(self, ready):
            return max(ready, key=lambda task: (task.task_name, task.index))

    monkeypatch.setattr(EngFusedInferAttention, "scheduling_policy", property(lambda self: PreferLaterTile()))
    result = _operator(1, s1=1, s2=5, t_s2c=2, t_s2v=2).run()
    order = result.tuning_result["schedule"]["subtask_order"]
    assert order.index("qk(0, 0)") < order.index("qk(0, 2)")
