# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Unit tests for scripts/validation/compare_traces.py (CAModel vs TileSim trace diff).

Fixtures are tiny inline dicts (not external files) so the tests pin the
parser/aggregator/reporter behavior without depending on absolute paths or
real operator workloads.
"""
from __future__ import annotations

import pytest

from scripts.validation.compare_traces import (
    DiffReport,
    aggregate,
    build_diff,
    compare,
    load_config,
    parse_camodel,
    parse_tilesim,
    render_csv,
    render_markdown,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _camodel_event(name, tid, detail=None, process_bytes=None, dur=1.0, ph="X"):
    args = {}
    if detail is not None:
        args["detail"] = detail
    if process_bytes is not None:
        args["process_bytes"] = str(process_bytes)
    return {"name": name, "tid": tid, "ph": ph, "dur": dur, "args": args, "pid": "core0.cubecore0"}


def _camodel_core_fixture():
    """A minimal CAModel trace covering each instruction + data path family."""
    return {"traceEvents": [
        _camodel_event("MMAD", "CUBE", dur=0.05),
        _camodel_event("LOAD_2D", "MTE1", detail="Src:L1,Dst:L0A,Dtype:B8", process_bytes=4096),
        _camodel_event("MOV_OUT_TO_L1_MULTI_ND2NZ", "MTE2", detail="Src:OUT,Dst:L1,Dtype:B16", process_bytes=32768),
        _camodel_event("FIX_L0C_TO_DST", "FIXP", detail="Src:L0C32,Dst:OUT", process_bytes=8192),
        _camodel_event("VEXP", "VECTOR", dur=0.02),
        # Noise that must NOT enter instruction counts:
        _camodel_event("BAR", "ALL", detail="PIPE:ALL"),       # barrier
        _camodel_event("ADD", "SCALAR", dur=0.001),            # scalar control
    ]}


def _tilesim_core_fixture():
    """TileSim trace equivalent to ``_camodel_core_fixture`` in normalized keys."""
    return {
        "schema_version": 1,
        "op_name": "FixtureFA",
        "events": [
            {"event_id": 0, "op": "mmad", "resource": "cube", "duration": 0.05, "data_transfer": {}},
            {"event_id": 1, "op": "copy", "resource": "aic_mte1", "duration": 0.02, "data_transfer": {"L1_2_L0A": 4096}},
            {"event_id": 2, "op": "copy", "resource": "aic_mte2", "duration": 0.3, "data_transfer": {"GM_2_L1": 32768}},
            {"event_id": 3, "op": "copy", "resource": "aic_fixpipe", "duration": 0.5, "data_transfer": {"L0C_2_GM": 8192}},
            {"event_id": 4, "op": "exp", "resource": "vec", "duration": 0.02, "data_transfer": {}},
        ],
        "summary": {
            "data_transfer_by_path_bytes": {
                "L1_2_L0A": 4096,
                "GM_2_L1": 32768,
                "L0C_2_GM": 8192,
            },
        },
    }


# A minimal inline registry for the mechanism / status tests.
def _minimal_cfg(known_instructions=None, known_paths=None):
    return {
        "camodel": {
            "ignore_tids": ["ALL", "SCALAR"],
            "endpoint_aliases": {"OUT": "GM", "L0C32": "L0C"},
            "instructions": [
                {"name": "MMAD", "tid": "CUBE", "key": "MMAD"},
                {"name": "VMULS", "tid": "VECTOR", "key": "VEC.mul"},
                {"name": "VSUB", "tid": "VECTOR", "key": "VEC.sub"},
            ],
            "data_paths": [
                {"src": "GM", "dst": "L1", "key": "GM->L1"},
                {"src": "L0C", "dst": "GM", "key": "L0C->GM"},
            ],
            "components": {"CUBE": "cube", "VECTOR": "vec"},
        },
        "tilesim": {
            "instructions": [
                {"op": "mmad", "resource": "*", "key": "MMAD"},
                {"op": "mul", "resource": "vec", "key": "VEC.mul"},
                {"op": "sub", "resource": "vec", "key": "VEC.sub"},
            ],
            "data_paths": [{"key": "GM_2_L1", "path": "GM->L1"}],
        },
        "known_gaps": {
            "instructions": known_instructions or [],
            "data_paths": known_paths or [],
        },
    }


def _core_cfg():
    """Inline registry used by the core reconciliation fixtures."""
    cfg = _minimal_cfg()
    cfg["camodel"]["instructions"] = [
        {"name": "MMAD", "tid": "CUBE", "key": "MMAD"},
        {"name": "LOAD_2D", "tid": "MTE1", "key": "MTE1"},
        {"name": "MOV_OUT_TO_L1_MULTI_ND2NZ", "tid": "MTE2", "key": "MTE2"},
        {"name": "FIX_L0C_TO_DST", "tid": "FIXP", "key": "FIX_L0C_TO_DST"},
        {"name": "VEXP", "tid": "VECTOR", "key": "VEC.exp"},
    ]
    cfg["camodel"]["data_paths"] = [
        {"src": "L1", "dst": "L0A", "key": "L1->L0A"},
        {"src": "GM", "dst": "L1", "key": "GM->L1"},
        {"src": "L0C", "dst": "GM", "key": "L0C->GM"},
    ]
    cfg["camodel"]["components"] = {
        "CUBE": "cube", "MTE1": "mte1", "MTE2": "mte2", "FIXP": "fixpipe", "VECTOR": "vec",
    }
    cfg["tilesim"]["instructions"] = [
        {"op": "mmad", "resource": "*", "key": "MMAD"},
        {"op": "copy", "resource": "aic_mte1", "key": "MTE1"},
        {"op": "copy", "resource": "aic_mte2", "key": "MTE2"},
        {"op": "copy", "resource": "aic_fixpipe", "key": "FIX_L0C_TO_DST"},
        {"op": "exp", "resource": "vec", "key": "VEC.exp"},
    ]
    cfg["tilesim"]["data_paths"] = [
        {"key": "L1_2_L0A", "path": "L1->L0A"},
        {"key": "GM_2_L1", "path": "GM->L1"},
        {"key": "L0C_2_GM", "path": "L0C->GM"},
    ]
    return cfg


def _by_key(rows):
    return {row.key: row for row in rows}


# --------------------------------------------------------------------------- #
# Core reconciliation
# --------------------------------------------------------------------------- #
def test_load_config_is_mapping(tmp_path):
    config_path = tmp_path / "trace_diff.yaml"
    config_path.write_text("camodel: {}\ntilesim: {}\n", encoding="utf-8")
    assert load_config(config_path) == {"camodel": {}, "tilesim": {}}


def test_core_reconciliation_matches_counts_and_bytes():
    cfg = _core_cfg()
    report = compare(_camodel_core_fixture(), _tilesim_core_fixture(), cfg)

    instr = _by_key(report.instructions)
    # Instruction counts align 1:1 for every modeled family.
    for key in ("MMAD", "MTE1", "MTE2", "FIX_L0C_TO_DST", "VEC.exp"):
        assert instr[key].camodel == instr[key].tilesim == 1, key
        assert instr[key].status == "matched", key

    # BAR (ALL) and ADD (SCALAR) are ignored, not counted, not unmapped.
    assert "BAR@ALL" not in report.camodel_unmapped
    assert "ADD@SCALAR" not in report.camodel_unmapped
    assert report.camodel_unmapped == {}


def test_core_reconciliation_matches_data_paths():
    cfg = _core_cfg()
    report = compare(_camodel_core_fixture(), _tilesim_core_fixture(), cfg)
    paths = _by_key(report.data_paths)
    assert paths["L1->L0A"].camodel == paths["L1->L0A"].tilesim == 4096
    assert paths["GM->L1"].camodel == paths["GM->L1"].tilesim == 32768
    # CAModel L0C32 + OUT aliases normalize to L0C->GM.
    assert paths["L0C->GM"].camodel == paths["L0C->GM"].tilesim == 8192
    for key in ("L1->L0A", "GM->L1", "L0C->GM"):
        assert paths[key].status == "matched", key


# --------------------------------------------------------------------------- #
# Status states
# --------------------------------------------------------------------------- #
def test_status_camodel_only_tilesim_only_and_mismatch():
    cfg = _minimal_cfg()
    camodel = {"traceEvents": [
        _camodel_event("MMAD", "CUBE"),
        _camodel_event("MMAD", "CUBE"),          # 2 MMAD -> mismatch vs TileSim's 1
        _camodel_event("VMULS", "VECTOR"),       # VEC.mul camodel-only
    ]}
    tilesim = {
        "events": [
            {"op": "mmad", "resource": "cube", "duration": 0.0, "data_transfer": {}},
            {"op": "sub", "resource": "vec", "duration": 0.0, "data_transfer": {}},  # VEC.sub tilesim-only
        ],
        "summary": {"data_transfer_by_path_bytes": {}},
    }
    report = compare(camodel, tilesim, cfg)
    instr = _by_key(report.instructions)
    assert instr["MMAD"].status == "mismatch"
    assert instr["MMAD"].camodel == 2 and instr["MMAD"].tilesim == 1
    assert instr["VEC.mul"].status == "camodel_only"
    assert instr["VEC.sub"].status == "tilesim_only"


def test_known_gap_overrides_mismatch_status():
    cfg = _minimal_cfg(known_instructions=["VEC.mul"])
    camodel = {"traceEvents": [_camodel_event("VMULS", "VECTOR")]}
    tilesim = {"events": [], "summary": {"data_transfer_by_path_bytes": {}}}
    report = compare(camodel, tilesim, cfg)
    instr = _by_key(report.instructions)
    assert instr["VEC.mul"].status == "known_gap"


# --------------------------------------------------------------------------- #
# Config mechanisms: alias, wildcard, unmapped
# --------------------------------------------------------------------------- #
def test_endpoint_alias_normalizes_out_and_l0c32():
    cfg = _minimal_cfg()
    camodel = {"traceEvents": [
        _camodel_event("MMAD", "CUBE", detail="Src:OUT,Dst:L1", process_bytes=100),
        # Unknown name on a known tid -> unmapped, not counted as instruction.
        _camodel_event("MYSTERY", "CUBE"),
    ]}
    items = parse_camodel(camodel, cfg)
    stats = aggregate(items, "camodel")
    # OUT->GM alias resolves the path; MMAD has no data path rule for GM->L1
    # here except it is configured, so bytes land on GM->L1.
    assert stats.data_paths["GM->L1"] == 100
    assert stats.unmapped == {"MYSTERY@CUBE": 1}


def test_tilesim_wildcard_resource_matches():
    cfg = _minimal_cfg()
    tilesim = {"events": [
        {"op": "mmad", "resource": "cube", "duration": 0.0, "data_transfer": {}},
        {"op": "mmad", "resource": "any_other_resource", "duration": 0.0, "data_transfer": {}},
    ], "summary": {"data_transfer_by_path_bytes": {}}}
    stats = aggregate(parse_tilesim(tilesim, cfg), "tilesim")
    assert stats.instructions["MMAD"] == 2


def test_tilesim_falls_back_to_event_data_transfer_without_summary():
    cfg = _minimal_cfg()
    tilesim = {"events": [
        {"op": "mmad", "resource": "cube", "duration": 0.0, "data_transfer": {"GM_2_L1": 500}},
    ]}  # no summary -> per-event data_transfer is the fallback source
    stats = aggregate(parse_tilesim(tilesim, cfg), "tilesim")
    assert stats.data_paths["GM->L1"] == 500


# --------------------------------------------------------------------------- #
# Output formats
# --------------------------------------------------------------------------- #
def test_render_markdown_has_three_tables_and_unmapped():
    cfg = _minimal_cfg(known_instructions=["VEC.mul"])
    camodel = {"traceEvents": [
        _camodel_event("VMULS", "VECTOR"),
        _camodel_event("MYSTERY", "CUBE"),
    ]}
    tilesim = {"events": [], "summary": {"data_transfer_by_path_bytes": {}}}
    report = compare(camodel, tilesim, cfg)
    md = render_markdown(report)
    assert "## Instruction count" in md
    assert "## Data transfer (bytes)" in md
    assert "## Time summary (us)" in md
    assert "known_gap" in md
    assert "Unmapped CAModel events" in md
    assert "MYSTERY@CUBE" in md


def test_render_csv_has_table_column_and_rows():
    report = compare(_camodel_core_fixture(), _tilesim_core_fixture(), _core_cfg())
    csv_text = render_csv(report)
    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    assert lines[0].startswith("table,key,camodel,tilesim,delta,status,note")
    tables = {ln.split(",")[0] for ln in lines[1:]}
    assert "instruction" in tables
    assert "data_path" in tables
    assert "component" in tables


def test_build_diff_returns_report_type():
    cfg = _minimal_cfg()
    ca = aggregate(parse_camodel({"traceEvents": [_camodel_event("MMAD", "CUBE")]}, cfg), "camodel")
    ts = aggregate(parse_tilesim({"events": [], "summary": {}}, cfg), "tilesim")
    report = build_diff(ca, ts, cfg)
    assert isinstance(report, DiffReport)
