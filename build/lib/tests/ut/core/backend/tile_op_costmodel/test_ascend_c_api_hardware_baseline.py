"""Hardware accuracy gates and explicitly separate COPY contract regressions."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

import core.backend.tile_op_costmodel.ascend_c_api  # noqa: F401 - register handlers
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch
from core.common.cce_vinst import CcePipe
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


BASELINE_DIR = Path(__file__).with_name("ascend_c_api_accuracy_baselines")
BASELINE_FILES = sorted(BASELINE_DIR.glob("*.json"))
UB2UB_BASELINE_ID = "a2_910b1_cann9_second_batch_ub2ub_pass_v1"
NAMESPACES = {
    "CcePipe": CcePipe,
    "CoreType": CoreType,
    "DType": DType,
    "MemLoc": MemLoc,
}


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if set(value) == {"$enum"}:
            namespace, member = str(value["$enum"]).split(".", 1)
            return getattr(NAMESPACES[namespace], member)
        return {key: _decode(item) for key, item in value.items()}
    return value


def _load_baselines():
    assert BASELINE_FILES, f"no hardware baselines found under {BASELINE_DIR}"
    baselines = []
    seen_ids = set()
    for path in BASELINE_FILES:
        baseline = json.loads(path.read_text(encoding="utf-8"))
        assert baseline["schema_version"] == 1, f"{path}: unsupported schema"
        assert baseline["accuracy_gates"]["ape_pct"] == 5.0, f"{path}: APE gate must be 5%"
        assert baseline["accuracy_gates"]["mape_pct"] == 3.0, f"{path}: MAPE gate must be 3%"
        assert baseline["case_count"] == len(baseline["cases"]), f"{path}: case_count mismatch"
        superseded = set(baseline.get("superseded_case_ids", []))
        assert superseded <= {case["case_id"] for case in baseline["cases"]}, (
            f"{path}: superseded case is not present in the cohort"
        )
        for case in baseline["cases"]:
            case_id = case["case_id"]
            assert case["correctness"] == "PASS", f"{case_id}: correctness is not PASS"
            assert case["structure"] == "PASS", f"{case_id}: structure is not PASS"
            assert case["model"]["opcode"] == case["api"], f"{case_id}: API/opcode mismatch"
            if case_id not in superseded:
                assert case_id not in seen_ids, f"duplicate baseline case: {case_id}"
                seen_ids.add(case_id)
        baselines.append((path, baseline))
    return baselines


BASELINES = _load_baselines()
HARDWARE_BASELINES = [
    (path, baseline) for path, baseline in BASELINES
    if baseline.get("measurement_contract") != "serialized_complete_transfer_delta_v1"
]
CASES = [
    pytest.param(path.name, baseline, case, id=case["case_id"])
    for path, baseline in HARDWARE_BASELINES
    for case in baseline["cases"]
    if case["case_id"] not in set(baseline.get("superseded_case_ids", []))
]


def _make_tensor(item):
    return TileEntity(
        item["name"],
        getattr(DType, item["dtype"]),
        getattr(MemLoc, item.get("mem", "UB")),
        item["shape"],
    )


def _make_op(baseline, case) -> TileOpEntity:
    spec = case["model"]
    arc = load_arc_config(baseline["architecture"])
    context = TileOpContext(
        arc,
        int(spec.get("core_num", 1)),
        bool(spec.get("barrier", False)),
        bool(spec.get("enable_small_pkt_bw", False)),
    )
    return TileOpEntity(
        case["case_id"],
        getattr(TileOpCode, spec["opcode"]),
        [_make_tensor(item) for item in spec.get("inputs", [])],
        [_make_tensor(item) for item in spec.get("outputs", [])],
        context,
        attrs=_decode(spec.get("attrs", {})),
    )


@lru_cache(maxsize=None)
def _predict(baseline_filename: str, case_id: str) -> dict[str, float]:
    baseline = next(item for path, item in BASELINES if path.name == baseline_filename)
    case = next(item for item in baseline["cases"] if item["case_id"] == case_id)
    spec = case["model"]
    op = _make_op(baseline, case)
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API, version=spec.get("version"))
    return {
        "cycles": float(result.cycles),
        "latency_cycles": float(result.latency) * baseline["hardware"]["clock_mhz"],
    }


def _errors(measured: float, predicted: float) -> tuple[float, float]:
    absolute = abs(predicted - measured)
    return absolute, absolute / abs(measured) * 100.0


def test_a2_basic_vector_baseline_is_the_frozen_relative_error_cohort():
    baseline = next(
        item for _, item in BASELINES if item["baseline_id"] == "a2_910b1_cann9_basic_vector_pass_v1"
    )

    assert baseline["case_count"] == 144
    assert baseline["selection"] == {
        "excluded_apis": ["SET_CMP_MASK"],
        "family": "basic_vector",
        "included_apis": [],
        "max_ape_pct": 15.0,
        "statuses": ["FAIL_ACCURACY", "PASS"],
    }
    assert len({case["case_id"] for case in baseline["cases"]}) == 144
    assert "SET_CMP_MASK" not in {case["api"] for case in baseline["cases"]}


def test_a2_second_batch_baselines_keep_distinct_measurement_contracts():
    vector = next(
        item for _, item in BASELINES
        if item["baseline_id"] == "a2_910b1_cann9_second_batch_vector_pass_v1"
    )
    reduce = next(
        item for _, item in BASELINES
        if item["baseline_id"] == "a2_910b1_cann9_second_batch_reduce_pass_v1"
    )
    ub2ub = next(
        item for _, item in BASELINES
        if item["baseline_id"] == "a2_910b1_cann9_second_batch_ub2ub_pass_v1"
    )

    assert vector["case_count"] == 43
    assert vector["measurement_contract"] == "serialized_complete_api_delta_v1"
    assert reduce["case_count"] == 18
    assert reduce["measurement_contract"] == "serialized_complete_api_delta_v1"
    assert {case["api"] for case in reduce["cases"]} == {
        "REDUCE_SUM", "REDUCE_MAX", "REDUCE_MIN",
    }
    assert ub2ub["case_count"] == 6
    assert ub2ub["measurement_contract"] == "serialized_complete_transfer_delta_v1"
    assert {case["api"] for case in ub2ub["cases"]} == {"DATA_COPY_UB2UB"}


@pytest.mark.parametrize("barrier", [False, True])
@pytest.mark.parametrize("baseline,case", [
    pytest.param(baseline, case, id=case["case_id"])
    for _, baseline in BASELINES if baseline["baseline_id"] == UB2UB_BASELINE_ID
    for case in baseline["cases"]
])
def test_ub2ub_baseline_shapes_use_plain_copy_timing(baseline, case, barrier):
    """Check the selected timing contract, not NPU completion accuracy."""
    op = _make_op(baseline, case)
    op.context = replace(op.context, barrier=barrier)
    expected = tile_op_dispatch(replace(op, opcode=TileOpCode.COPY, attrs={}), TileOpType.PLAIN)
    actual = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    assert actual.cycles == pytest.approx(expected.cycles)
    assert actual.latency == pytest.approx(expected.latency)
    assert actual.unit_latency == pytest.approx(expected.unit_latency)
    byte_count = case["count"] * op.o_operand[0].data_type_str.size
    assert sum(item.args.get("bytes", 0) for item in actual.cce_list) == byte_count
    assert expected.data_transfer == {(MemLoc.UB, MemLoc.UB): byte_count}


@pytest.mark.parametrize(("baseline_filename", "baseline", "case"), CASES)
def test_ascend_c_api_matches_each_hardware_baseline_case(baseline_filename, baseline, case):
    measured = float(case["measured_cycles"])
    gates = baseline["accuracy_gates"]
    # The scheduler uses latency, so a correct cycle counter alone is not
    # sufficient evidence that the calibrated API timing reaches the caller.
    for metric, predicted in _predict(baseline_filename, case["case_id"]).items():
        absolute, ape = _errors(measured, predicted)
        assert ape <= gates["ape_pct"], (
            f"{case['case_id']} {metric}: measured={measured:.6f}, predicted={predicted:.6f}, "
            f"absolute_error={absolute:.6f}, APE={ape:.3f}%"
        )


@pytest.mark.parametrize(
    ("baseline_path", "baseline"),
    [pytest.param(path, baseline, id=baseline["baseline_id"]) for path, baseline in HARDWARE_BASELINES],
)
def test_ascend_c_api_hardware_baseline_mape(baseline_path, baseline):
    apes = {"cycles": [], "latency_cycles": []}
    superseded = set(baseline.get("superseded_case_ids", []))
    for case in baseline["cases"]:
        if case["case_id"] in superseded:
            continue
        measured = float(case["measured_cycles"])
        for metric, predicted in _predict(baseline_path.name, case["case_id"]).items():
            _, ape = _errors(measured, predicted)
            apes[metric].append(ape)

    for metric, errors in apes.items():
        mape = sum(errors) / len(errors)
        assert mape <= baseline["accuracy_gates"]["mape_pct"], f"{metric} MAPE={mape:.3f}%"
