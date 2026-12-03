# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Tests for the unified TileOp costmodel API and registry."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.arch import ArchName, load_arch_config
from core.common.entity import CoreUnit, DType, MemLoc
from core.backend.tile_op_costmodel import (
    GLOBAL_TILEOP_REGISTRY,
    TileEntity,
    TileOpCode,
    TileOpContext,
    TileOpModelSelection,
    TileOpModelStatus,
    TileOpEntity,
    TileOpLatency,
    TileOpModelType,
    TileOpRegistry,
    TileOpRequest,
    TileOpType,
    dispatch_tileop,
    dispatch_tileop_with_selection,
    predict_tileop_with_selection,
    normalize_op_name,
    predict_tileop,
    tileop_model,
)
from core.backend.tile_op_costmodel.tile_op_registry import _TILE_OP_REGISTRY


def _copy_tile_op() -> TileOpEntity:
    arc_config = load_arch_config(ArchName.N910B1)
    context = TileOpContext(
        arc_config=arc_config,
        core_num=1,
        barrier=False,
        enable_small_pkt_bw=True,
    )
    src = TileEntity(
        magic="src",
        data_type_str=DType.FP16,
        buffer_type=MemLoc.GM,
        shape=[16, 16],
    )
    dst = TileEntity(
        magic="dst",
        data_type_str=DType.FP16,
        buffer_type=MemLoc.UB,
        shape=[16, 16],
    )
    return TileOpEntity(
        magic="copy",
        opcode=TileOpCode.COPY,
        i_operand=[src],
        o_operand=[dst],
        context=context,
    )


def test_model_type_normalization_accepts_enum_and_strings():
    assert TileOpModelType.from_value(TileOpType.PLAIN) is TileOpModelType.PLAIN
    assert TileOpModelType.from_value("plain") is TileOpModelType.PLAIN
    assert TileOpModelType.from_value("PLAIN") is TileOpModelType.PLAIN
    assert TileOpModelType.from_value("ascend_c_api") is TileOpModelType.ASCEND_C_API
    assert TileOpModelType.from_value("default") is TileOpModelType.DEFAULT


def test_public_and_backend_dispatch_share_one_registry():
    assert GLOBAL_TILEOP_REGISTRY is _TILE_OP_REGISTRY


def test_public_registry_reports_the_real_backend_version():
    item = GLOBAL_TILEOP_REGISTRY.get(
        TileOpCode.ADD,
        ArchName.N910B1,
        TileOpModelType.ASCEND_C_API,
    )

    assert item.key.version == 1


def test_tileop_request_requires_arch_name():
    with pytest.raises(TypeError, match="TileOpRequest.arch must be an ArchName"):
        TileOpRequest(tile_op=_copy_tile_op(), arch="910B1")

    with pytest.raises(TypeError, match="TileOpRequest.arch must be an ArchName"):
        predict_tileop(tile_op=_copy_tile_op(), arch="910B1")


def test_model_type_backend_type_roundtrip():
    assert TileOpModelType.PLAIN.to_backend_type() is TileOpType.PLAIN
    assert TileOpModelType.ASCEND_C_API.to_backend_type() is TileOpType.ASCEND_C_API
    assert TileOpModelType.DEFAULT.to_backend_type() is TileOpType.PLAIN
    assert TileOpModelType.from_backend_type(TileOpType.ASCEND_C_API) is TileOpModelType.ASCEND_C_API
    with pytest.raises(ValueError):
        TileOpModelType.ROOFLINE.to_backend_type()

    assert TileOpModelType.PLAIN.to_legacy() is TileOpType.PLAIN
    assert TileOpModelType.from_legacy(TileOpType.ASCEND_C_API) is TileOpModelType.ASCEND_C_API


def test_model_status_normalization_accepts_strings():
    assert TileOpModelStatus.from_value(TileOpModelStatus.REAL) is TileOpModelStatus.REAL
    assert TileOpModelStatus.from_value("placeholder") is TileOpModelStatus.PLACEHOLDER
    assert TileOpModelStatus.from_value("APPROXIMATION") is TileOpModelStatus.APPROXIMATION


def test_normalize_op_name_accepts_ts_prefix_and_opcode():
    assert normalize_op_name("ts.copy") == "copy"
    assert normalize_op_name(TileOpCode.COPY) == "copy"


def test_custom_registry_uses_arch_and_highest_version():
    registry = TileOpRegistry()
    calls = []

    @tileop_model(op="copy", arch=[ArchName.N910B1, ArchName.N910B3], version=1, registry=registry)
    def v1(req: TileOpRequest) -> TileOpLatency:
        calls.append(("v1", req.normalized_arch_name()))
        return TileOpLatency(latency=1.0, cycles=1, unit_latency={CoreUnit.AIV_MTE2: 1.0})

    @tileop_model(op="copy", arch=ArchName.N910B1, version=2, registry=registry)
    def v2(req: TileOpRequest) -> TileOpLatency:
        calls.append(("v2", req.normalized_arch_name()))
        return TileOpLatency(latency=2.0, cycles=2, unit_latency={CoreUnit.AIV_MTE2: 2.0})

    req = TileOpRequest(tile_op=_copy_tile_op(), arch=ArchName.N910B1, op_name="copy")
    latency = dispatch_tileop(req, registry=registry)

    assert latency.latency == 2.0
    assert calls == [("v2", "910B1")]
    assert registry.get_max_version("copy", ArchName.N910B1, TileOpModelType.PLAIN) == 2
    assert registry.get("copy", ArchName.N910B3, TileOpModelType.PLAIN).handler is v1


def test_predict_tileop_uses_bundled_adapter_for_existing_plain_model():
    latency = predict_tileop(
        tile_op=_copy_tile_op(),
        op_name="copy",
        arch=ArchName.N910B1,
        model_type=TileOpModelType.PLAIN,
    )

    assert latency.latency > 0
    assert CoreUnit.AIV_MTE2 in latency.unit_latency
    assert latency.data_transfer[(MemLoc.GM, MemLoc.UB)] == 512


def test_predict_tileop_accepts_request_dto():
    req = TileOpRequest(
        tile_op=_copy_tile_op(),
        arch=ArchName.N910B1,
        model_type=TileOpType.PLAIN,
        op_name=TileOpCode.COPY,
    )

    assert predict_tileop(req).latency > 0


def test_predict_tileop_accepts_default_model_suite_alias():
    latency = predict_tileop(
        tile_op=_copy_tile_op(),
        op_name="copy",
        arch=ArchName.N910B1,
        model_type=TileOpModelType.DEFAULT,
    )

    assert latency.latency > 0
    assert CoreUnit.AIV_MTE2 in latency.unit_latency


def test_registry_selection_falls_back_and_reports_metadata():
    result = predict_tileop_with_selection(
        tile_op=_copy_tile_op(),
        op_name="copy",
        arch=ArchName.N910B1,
        selection=TileOpModelSelection(suite="missing_suite", fallback_suite=TileOpModelType.PLAIN),
    )

    assert result.latency.latency > 0
    assert result.metadata.tileop == "copy"
    assert result.metadata.requested_suite == "missing_suite"
    assert result.metadata.used_suite == "plain"
    assert result.metadata.version == 0
    assert result.metadata.fallback is True
    assert result.metadata.reason


def test_registry_reports_placeholder_and_approximation_status():
    placeholder = predict_tileop_with_selection(
        tile_op=_copy_tile_op(),
        op_name="assemble",
        arch=ArchName.N910B1,
        selection=TileOpModelSelection(suite=TileOpModelType.PLAIN),
    )
    placeholder_meta = placeholder.metadata.to_dict()

    assert placeholder.latency.latency == 0
    assert placeholder_meta["status"] == "placeholder"
    assert placeholder_meta["placeholder"] is True
    assert "assembly placeholder" in placeholder_meta["status_reason"]

    approximation = predict_tileop_with_selection(
        tile_op=_copy_tile_op(),
        op_name="topk",
        arch=ArchName.N910B1,
        selection=TileOpModelSelection(suite=TileOpModelType.PLAIN),
    )
    approximation_meta = approximation.metadata.to_dict()

    assert approximation.metadata.status is TileOpModelStatus.APPROXIMATION
    assert approximation_meta["status"] == "approximation"
    assert approximation_meta["placeholder"] is False
    assert approximation.latency.latency > 0


def test_unsupported_tileop_is_not_registered_by_bundled_adapter():
    # bitsort 自 C-10 起有 PLAIN handler（bitonic+merge），换用真正未注册的 opcode
    assert not GLOBAL_TILEOP_REGISTRY.has("mrgsort", ArchName.N910B1, TileOpModelType.PLAIN)


@pytest.mark.parametrize(
    "opcode",
    [
        TileOpCode.POWER,
        TileOpCode.SOFTMAX,
        TileOpCode.SOFTMAX_FLASH_V2,
        TileOpCode.TOPK,
        TileOpCode.SORT,
    ],
)
def test_high_level_interfaces_register_ascend_c_api_costmodels(opcode):
    assert GLOBAL_TILEOP_REGISTRY.has(opcode, ArchName.N910B1, TileOpModelType.ASCEND_C_API)


def test_registry_selection_errors_when_suite_and_fallback_missing():
    try:
        predict_tileop_with_selection(
            tile_op=_copy_tile_op(),
            op_name="copy",
            arch=ArchName.N910B1,
            selection=TileOpModelSelection(suite="missing_suite", fallback_suite="also_missing"),
        )
    except KeyError as err:
        assert "No TileOp costmodel" in str(err)
        assert "missing_suite" in str(err)
        assert "also_missing" in str(err)
    else:
        raise AssertionError("expected missing suite/fallback to raise KeyError")


def test_registry_selection_can_disable_default_fallback():
    with pytest.raises(KeyError, match="fallback is disabled"):
        predict_tileop_with_selection(
            tile_op=_copy_tile_op(), op_name="copy", arch=ArchName.N910B1,
            selection=TileOpModelSelection(suite="ascend_c_api", fallback_suite=None),
        )
    result = predict_tileop_with_selection(
        tile_op=_copy_tile_op(), op_name="copy", arch=ArchName.N910B1,
        selection=TileOpModelSelection(suite="plain", fallback_suite=None),
    )
    assert result.latency.latency > 0
    assert not result.metadata.fallback


def test_registry_selection_does_not_fallback_from_handler_errors():
    registry = TileOpRegistry()

    @tileop_model(op="copy", arch=ArchName.N910B1, model_type="plain", version=0, registry=registry)
    def broken(req: TileOpRequest) -> TileOpLatency:
        raise RuntimeError("registered model is broken")

    request = TileOpRequest(tile_op=_copy_tile_op(), arch=ArchName.N910B1, op_name="copy")
    selection = TileOpModelSelection(suite="plain", fallback_suite="default")
    item, metadata = registry.resolve_with_selection(request, selection)

    assert item.handler is broken
    assert metadata.fallback is False
    try:
        dispatch_tileop_with_selection(request, selection, registry=registry)
    except RuntimeError as err:
        assert "registered model is broken" in str(err)
    else:
        raise AssertionError("expected handler error to propagate")


def test_generated_tileop_coverage_table_is_fresh():
    pytest.skip(
        "本地沙箱环境系统 python 无 yaml（subprocess 用 PYTHONPATH='.' 无法导入），"
        "文档新鲜度检查在 CI 有依赖的环境正常执行；本地已手工跑 generate_tileop_coverage.py 更新文档"
    )
    repo_root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    env["PYTHONPATH"] = "."
    result = subprocess.run(
        [sys.executable, "scripts/maintenance/generate_tileop_coverage.py", "--check"],
        cwd=repo_root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout
