"""Check physical workspace handoffs in the DeepSeek V4 engineering DSLs."""
import pytest

import tilesim as ts
from core.backend.planning import AxisMapping
from ops.eng._deepseek_v4_hot_ops.expert_routed import expert_routed
from ops.eng._deepseek_v4_hot_ops.lm_head import lm_head


@pytest.mark.parametrize("groups", [1, 2])
def test_four_slot_expert_input_waits_for_both_projections(groups):
    target = ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=groups, aiv_core_num=2 * groups)
    result = ts.simulate_operator(
        expert_routed,
        dynamic_shape=dict(T_TOKENS=40, M_TILE=8, D=128, MOE_INTER=64,
                           GATE_N_TILE=32, GATE_K_TILE=32, W2_N_TILE=32, W2_K_TILE=32, QUANT_TILE=32,
                           DTYPE_X="bfloat16", DTYPE_WI8="int8", DTYPE_OUT="bfloat16",
                           INT8_SCALE_MAX=127., INT8_AMAX_EPS=1e-7, SWIGLU_LIMIT=1., HAS_SWIGLU_LIMIT=0),
        core_mapping=AxisMapping(cv_group_dim="tc"),
        backend_config=ts.build_backend_config(
            target=target, eval_config=ts.EvalConfig(l2_cache={"model": "sdcm", "on_unsupported": "error"})),
    )
    assert result.tuning_result["l2_cache"]["status"] == "modeled"
    copies = {e["subtask_id"]: e for e in result.trace if e["workspace"] == "x_i8_ws"}
    for tile in range(5):
        for task in ("x_quant", "gate_proj_mm", "up_proj_mm"):
            event = copies[f"{task}({tile},)"]
            assert event["workspace_slot"] == tile % 4
            assert event["cv_group"] == tile % groups

    first, next_tile = sorted((0, 4), key=lambda tile: copies[f"x_quant({tile},)"]["start"])
    next_write = copies[f"x_quant({next_tile},)"]
    predecessors = {pred["event_id"] for pred in next_write["predecessors"] if pred["kind"] == "sync"}
    for task in ("gate_proj_mm", "up_proj_mm"):
        reader = copies[f"{task}({first},)"]
        assert reader["event_id"] in predecessors
        assert reader["end"] <= next_write["start"]


@pytest.mark.parametrize("vocab, mode, readers", [(32, "fifo", 1), (80, "broadcast", 3)])
def test_lm_head_handoff_counts_actual_vocabulary_tiles(vocab, mode, readers):
    result = ts.simulate_operator(
        lm_head,
        dynamic_shape=dict(T_TOKENS=8, D=64, VOCAB_TP=vocab, T_TILE=8, M_TILE=8, N_TILE=32, K_TILE=32,
                           DTYPE_X="bfloat16", DTYPE_WI8="int8", DTYPE_SCALE="float32", DTYPE_OUT="bfloat16",
                           INT8_SCALE_MAX=127., INT8_AMAX_EPS=1e-7),
        target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=1, aiv_core_num=2),
        output_options=ts.OutputOptions(retain_debug_timeline=True),
    )
    for channel in ("x_i8_pipe", "x_scale_pipe"):
        actions = [a for a in result.tuning_result["channel_actions"] if a["channel"] == channel]
        pushes = [a for a in actions if a["action"] == "push"]
        assert len(pushes) == 1
        assert (pushes[0]["mode"], pushes[0]["fanout"]) == (mode, readers)
        pops = [a for a in actions if a["action"] == "pop"]
        assert len(pops) == readers
        assert [a["released"] for a in pops] == [False] * (readers - 1) + [True]
