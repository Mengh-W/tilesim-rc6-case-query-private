# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""
System-level correctness tests for EvalByPredecessorImpl (by_predecessor_pipeline).

Test categories
---------------
T1  No-sync MatMul      PRED must equal RULE (no flags → same schedule)
T2  DAG invariants      end = start + dur,  start ≥ max(pred.end)
T3  Sync ordering       SET fires after its pipe; WAIT fires after SET;
                        successors of WAIT start ≥ wait.end
T4  Multi-core parallel each core's first real op starts near t=0
T5  Component times     cube/mte1/mte2/fixpipe/vec/aiv_mte2/aiv_mte3 match RULE
T6  Latency monotone    bigger problem → higher latency; more cores → lower latency
T7  Predecessor graph   SET_FLAG/WAIT_FLAG both have ≥ 1 predecessor
T8  Stage ordering      FFN Stage1 → Stage2 → Stage3 timing is monotone per core
"""

import pytest
from copy import copy

from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam
from core.common.backend_config import EvaluationType
from core.common.tile_op_enum import TileOpCode
from core.common.entity import DType
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.build_predecessors import (
    build_predecessors as _orig_build,
)
from ops.agents.dense_relu_ffn import EngDenseReluFfn
from ops.engineering_model.cube_op.matmul_l0 import EngMatmulL0
from ops.engineering_model.cube_op.tiling_strategy.matmul_tiling import MatMulTilingPredictor

# ---------------------------------------------------------------------------
# Constants / shared fixtures
# ---------------------------------------------------------------------------

ACCEL = "core/config/arc_config/910B1/910B1.yaml"
TOL = 1e-6
SYNC_CODES = {TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG, TileOpCode.BARRIER}


class _PredFFN(EngDenseReluFfn):
    @property
    def eval_type(self):
        return EvaluationType.ENG_PIPE_BY_PREDECESSOR


class _PredMatmul(EngMatmulL0):
    @property
    def eval_type(self):
        return EvaluationType.ENG_PIPE_BY_PREDECESSOR


def _ffn_input(tokens, hidden, intermediate, output, aic, aiv, tuning):
    return OperatorInput(
        accelerator=ACCEL,
        input_dict={"tokens": tokens, "hidden": hidden,
                    "intermediate": intermediate, "output": output, "dtype": "FP16"},
        aic_core_num=aic, aiv_core_num=aiv,
        param=OperatorExtraParam(tuning_candidates=[tuning]),
    )


def _matmul_input(m, k, n, aic, tuning):
    return OperatorInput(
        accelerator=ACCEL,
        input_dict={"m": m, "k": k, "n": n,
                    "input_dtype": "FP16", "output_dtype": "FP16"},
        aic_core_num=aic, aiv_core_num=aic,
        param=OperatorExtraParam(tuning_candidates=[tuning]),
    )


# ---------------------------------------------------------------------------
# Capture fixture: monkey-patches build_predecessors to capture ScheduledOps
# ---------------------------------------------------------------------------

@pytest.fixture
def captured_sops(monkeypatch):
    """Captures the last build_predecessors() result from EvalByPredecessorImpl."""
    import core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.eval_by_predecessor as ev_mod

    _sops = []

    def _patched(sub_task_list, eval_ctx, mutex_config):
        result = _orig_build(sub_task_list, eval_ctx, mutex_config)
        _sops.clear()
        _sops.extend(result)
        return result

    monkeypatch.setattr(ev_mod, "build_predecessors", _patched)
    return _sops


# ---------------------------------------------------------------------------
# T1  No-sync MatMul: PRED == RULE
# ---------------------------------------------------------------------------

_MATMUL_CONFIGS = [
    (128, 256, 128, 1),
    (256, 512, 256, 2),
    (512, 1024, 512, 4),
]

_COMPARE_FIELDS = [
    "latency", "aic_cube_time", "aic_mte1_time", "aic_mte2_time",
    "aic_fixpipe_time", "aic_cycles",
]

_predictor = MatMulTilingPredictor(chip=ACCEL)


@pytest.mark.parametrize("m,k,n,aic", _MATMUL_CONFIGS)
def test_t1_nosync_matmul_matches_rule(m, k, n, aic):
    """No-sync MatMul: BY_PREDECESSOR must produce identical results to BY_RULE."""
    _, tuning = _predictor.predict_tiling(m, n, k, DType.FP16, False, False)
    inp = _matmul_input(m, k, n, aic, tuning)
    res_rule = EngMatmulL0(inp).run()
    res_pred = _PredMatmul(inp).run()
    for f in _COMPARE_FIELDS:
        vr = getattr(res_rule, f)
        vp = getattr(res_pred, f)
        assert abs(vr - vp) <= TOL, f"{f}: rule={vr} pred={vp}"


# ---------------------------------------------------------------------------
# T2  DAG invariants
# ---------------------------------------------------------------------------

_FFN_SMALL = {"TM1": 32, "TN1": 128, "TK1": 64, "TM2": 32, "TN2": 128, "TK2": 64}
_FFN_MED   = {"TM1": 64, "TN1": 256, "TK1": 128, "TM2": 64, "TN2": 256, "TK2": 128}

_DAG_CONFIGS = [
    ("ffn_1core", _ffn_input(32, 128, 256, 128, 1, 1, _FFN_SMALL)),
    ("ffn_2core", _ffn_input(64, 256, 512, 256, 2, 2, _FFN_SMALL)),
    ("ffn_4core", _ffn_input(256, 1024, 2048, 1024, 4, 4, _FFN_MED)),
]


@pytest.mark.parametrize("name,inp", _DAG_CONFIGS)
def test_t2_dag_invariants(name, inp, captured_sops):
    """Every ScheduledOp satisfies end=start+dur and start≥max(pred.end)."""
    _PredFFN(inp).run()
    sops = list(captured_sops)
    assert sops, "No ScheduledOps captured"

    for sop in sops:
        # end = start + duration
        expected_end = round(sop.start_time + sop.duration, 9)
        assert abs(sop.end_time - expected_end) <= TOL, (
            f"[{name}] op={sop.op.op_code.value} end={sop.end_time} != start+dur={expected_end}")

        # start >= max(pred.end)
        if sop.predecessors:
            max_pred = max(p.end_time for p in sop.predecessors)
            assert sop.start_time >= max_pred - TOL, (
                f"[{name}] op={sop.op.op_code.value} start={sop.start_time} < max_pred={max_pred}")

        # no negative times
        assert sop.start_time >= -TOL, f"[{name}] negative start_time"
        assert sop.end_time >= -TOL, f"[{name}] negative end_time"


# ---------------------------------------------------------------------------
# T3  Sync ordering
# ---------------------------------------------------------------------------

_SYNC_CONFIGS = [
    ("ffn_1core", _ffn_input(32, 128, 256, 128, 1, 1, _FFN_SMALL)),
    ("ffn_2core", _ffn_input(64, 256, 512, 256, 2, 2, _FFN_SMALL)),
]


@pytest.mark.parametrize("name,inp", _SYNC_CONFIGS)
def test_t3_sync_ordering(name, inp, captured_sops):
    """SET_FLAG fires after its pipe; WAIT_FLAG fires after SET_FLAG."""
    _PredFFN(inp).run()
    sops = list(captured_sops)

    set_ops: dict[str, list] = {}
    wait_ops: dict[str, list] = {}
    for sop in sops:
        if sop.op.op_code == TileOpCode.SET_FLAG:
            fid = sop.op.config.get("flag_id", "")
            set_ops.setdefault(fid, []).append(sop)
        elif sop.op.op_code == TileOpCode.WAIT_FLAG:
            fid = sop.op.config.get("flag_id", "")
            wait_ops.setdefault(fid, []).append(sop)

    # SET_FLAG must have ≥ 1 predecessor
    for fid, sets in set_ops.items():
        for s in sets:
            assert s.predecessors, f"[{name}] SET_FLAG({fid}) c{s.sub_task.core_idx} has no predecessor"

    # WAIT_FLAG must have the SET_FLAG as one of its predecessors
    for fid, waits in wait_ops.items():
        for w in waits:
            set_preds = [p for p in w.predecessors if p.op.op_code == TileOpCode.SET_FLAG]
            assert set_preds, (
                f"[{name}] WAIT_FLAG({fid}) c{w.sub_task.core_idx} has no SET_FLAG predecessor")

    # WAIT end_time >= SET end_time (same core)
    for fid, waits in wait_ops.items():
        sets = set_ops.get(fid, [])
        for w in waits:
            for s in sets:
                if s.sub_task.core_idx == w.sub_task.core_idx:
                    assert w.end_time >= s.end_time - TOL, (
                        f"[{name}] WAIT({fid}) end={w.end_time:.6f} < SET end={s.end_time:.6f}")

    # Successors of WAIT_FLAG must start >= wait.end
    pred_of: dict[int, list] = {}
    for sop in sops:
        for p in sop.predecessors:
            pred_of.setdefault(id(p), []).append(sop)

    for fid, waits in wait_ops.items():
        for w in waits:
            for succ in pred_of.get(id(w), []):
                assert succ.start_time >= w.end_time - TOL, (
                    f"[{name}] successor of WAIT({fid}) starts at {succ.start_time:.6f} "
                    f"< wait.end={w.end_time:.6f}")


# ---------------------------------------------------------------------------
# T4  Multi-core independence
# ---------------------------------------------------------------------------

_MC_CONFIGS = [
    ("ffn_2core", _ffn_input(64, 256, 512, 256, 2, 2, _FFN_SMALL)),
    ("ffn_4core", _ffn_input(256, 1024, 2048, 1024, 4, 4, _FFN_MED)),
]


@pytest.mark.parametrize("name,inp", _MC_CONFIGS)
def test_t4_multicore_independence(name, inp, captured_sops):
    """All cores start their first real op near t=0 (no sequential core stacking)."""
    res = _PredFFN(inp).run()
    sops = list(captured_sops)

    first_start: dict[int, float] = {}
    for sop in sops:
        if sop.op.op_code not in SYNC_CODES:
            c = sop.sub_task.core_idx
            if c not in first_start or sop.start_time < first_start[c]:
                first_start[c] = sop.start_time

    assert first_start, "No real ops captured"

    for c, t in first_start.items():
        assert t <= res.latency * 0.05, (
            f"[{name}] core {c} first op at t={t:.4f} (>5% of latency={res.latency:.4f})")


# ---------------------------------------------------------------------------
# T5  Component times match BY_RULE
# ---------------------------------------------------------------------------

_COMPONENT_FIELDS = [
    "aic_cube_time", "aic_mte1_time", "aic_mte2_time", "aic_fixpipe_time",
    "aiv_vec_time", "aiv_mte2_time", "aiv_mte3_time", "aic_cycles", "aiv_cycles",
]

_COMP_CONFIGS = [
    ("ffn_1core_tiny",   _ffn_input(32, 128, 256, 128, 1, 1, _FFN_SMALL)),
    ("ffn_2core_small",  _ffn_input(64, 256, 512, 256, 2, 2, _FFN_SMALL)),
    ("ffn_4core_medium", _ffn_input(256, 1024, 2048, 1024, 4, 4, _FFN_MED)),
]


@pytest.mark.parametrize("name,inp", _COMP_CONFIGS)
def test_t5_component_times_match_rule(name, inp):
    """Per-unit component times must equal BY_RULE (same compute, different scheduling)."""
    res_rule = EngDenseReluFfn(inp).run()
    res_pred = _PredFFN(inp).run()
    for f in _COMPONENT_FIELDS:
        vr = getattr(res_rule, f)
        vp = getattr(res_pred, f)
        assert abs(vr - vp) <= TOL, f"[{name}] {f}: rule={vr:.6f} pred={vp:.6f}"


# ---------------------------------------------------------------------------
# T6  Latency monotonicity
# ---------------------------------------------------------------------------

def test_t6_larger_tokens_higher_latency():
    """Doubling token count increases latency."""
    tuning = _FFN_SMALL
    lat_small = _PredFFN(_ffn_input(32, 128, 256, 128, 1, 1, tuning)).run().latency
    lat_large = _PredFFN(_ffn_input(64, 128, 256, 128, 1, 1, tuning)).run().latency
    assert lat_large > lat_small, f"Expected lat_large={lat_large:.4f} > lat_small={lat_small:.4f}"


def test_t6_more_cores_lower_latency():
    """Using more cores reduces latency."""
    tuning = _FFN_MED
    lat_1c = _PredFFN(_ffn_input(256, 1024, 2048, 1024, 1, 1, tuning)).run().latency
    lat_4c = _PredFFN(_ffn_input(256, 1024, 2048, 1024, 4, 4, tuning)).run().latency
    assert lat_4c <= lat_1c + TOL, f"4-core={lat_4c:.4f} should be ≤ 1-core={lat_1c:.4f}"


def test_t6_matmul_multicore_reduces_latency():
    """MatMul: 2-core latency ≤ 1-core latency."""
    _, tuning = _predictor.predict_tiling(256, 256, 256, DType.FP16, False, False)
    lat_1c = _PredMatmul(_matmul_input(256, 256, 256, 1, tuning)).run().latency
    lat_2c = _PredMatmul(_matmul_input(256, 256, 256, 2, tuning)).run().latency
    assert lat_2c <= lat_1c + TOL, f"2-core={lat_2c:.4f} should be ≤ 1-core={lat_1c:.4f}"


# ---------------------------------------------------------------------------
# T7  Predecessor graph completeness
# ---------------------------------------------------------------------------

_PRED_CONFIGS = [
    ("ffn_1core", _ffn_input(32, 128, 256, 128, 1, 1, _FFN_SMALL)),
    ("ffn_2core", _ffn_input(64, 256, 512, 256, 2, 2, _FFN_SMALL)),
]


@pytest.mark.parametrize("name,inp", _PRED_CONFIGS)
def test_t7_predecessor_completeness(name, inp, captured_sops):
    """SET_FLAG and WAIT_FLAG always have ≥ 1 predecessor."""
    _PredFFN(inp).run()
    sops = list(captured_sops)

    for sop in sops:
        if sop.op.op_code == TileOpCode.SET_FLAG:
            assert sop.predecessors, (
                f"[{name}] c{sop.sub_task.core_idx} SET_FLAG({sop.op.config.get('flag_id','?')}) "
                f"has no predecessor")
        elif sop.op.op_code == TileOpCode.WAIT_FLAG:
            assert sop.predecessors, (
                f"[{name}] c{sop.sub_task.core_idx} WAIT_FLAG({sop.op.config.get('flag_id','?')}) "
                f"has no predecessor")

    # Non-first real ops with non-zero start time must have predecessors
    by_core: dict[int, list] = {}
    for sop in sops:
        by_core.setdefault(sop.sub_task.core_idx, []).append(sop)

    for core_idx, core_sops in by_core.items():
        first_real = None
        for sop in core_sops:
            if sop.op.op_code not in SYNC_CODES:
                if first_real is None:
                    first_real = sop
                elif not sop.predecessors and sop.start_time > TOL:
                    pytest.fail(
                        f"[{name}] c{core_idx} {sop.op.op_code.value} "
                        f"start={sop.start_time:.6f} has no predecessor but non-zero start")


# ---------------------------------------------------------------------------
# T8  FFN pipeline stage ordering per core
# ---------------------------------------------------------------------------

_STAGE_CONFIGS = [
    ("ffn_1core", _ffn_input(32, 128, 256, 128, 1, 1, _FFN_SMALL)),
    ("ffn_2core", _ffn_input(64, 256, 512, 256, 2, 2, _FFN_SMALL)),
]


@pytest.mark.parametrize("name,inp", _STAGE_CONFIGS)
def test_t8_stage_ordering(name, inp, captured_sops):
    """FFN pipeline stages execute in order: Stage1(AIC)→Stage2(AIV)→Stage3(AIC)."""
    _PredFFN(inp).run()
    sops = list(captured_sops)

    by_core: dict[int, list] = {}
    for sop in sops:
        by_core.setdefault(sop.sub_task.core_idx, []).append(sop)

    for core_idx, core_sops in by_core.items():
        set_relu = wait_relu = relu_op = set_mm2 = wait_mm2 = None

        for sop in core_sops:
            fid = (sop.op.config.get("flag_id", "")
                   if sop.op.op_code in (TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG) else "")
            if "relu" in fid:
                if sop.op.op_code == TileOpCode.SET_FLAG:
                    set_relu = sop
                else:
                    wait_relu = sop
            elif "mm2" in fid:
                if sop.op.op_code == TileOpCode.SET_FLAG:
                    set_mm2 = sop
                else:
                    wait_mm2 = sop
            elif sop.op.op_code == TileOpCode.RELU:
                relu_op = sop

        if not (set_relu and wait_relu and relu_op and set_mm2 and wait_mm2):
            continue  # core doesn't have a full pipeline (e.g. boundary tile)

        assert set_relu.end_time > TOL, (
            f"[{name}] c{core_idx} set_relu fires at t≈0 — no Stage1 AIC predecessor")

        assert relu_op.start_time >= wait_relu.end_time - TOL, (
            f"[{name}] c{core_idx} RELU starts={relu_op.start_time:.6f} "
            f"< wait_relu.end={wait_relu.end_time:.6f}")

        assert set_mm2.end_time >= relu_op.end_time - TOL, (
            f"[{name}] c{core_idx} set_mm2 fires before RELU ends")

        assert wait_mm2.end_time >= set_mm2.end_time - TOL, (
            f"[{name}] c{core_idx} wait_mm2 fires before set_mm2")
