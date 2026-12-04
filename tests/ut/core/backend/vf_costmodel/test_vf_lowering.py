# Copyright (c) Huawei Technologies Co., Ltd. 2026- 2026. All rights reserved.
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, EvalConfig, resolve_backend
from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.common.vinst import VInst
from core.frontend.ir.mir.event_view import Event, ResourceId
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfSegment
from core.backend.evaluation import duration_provider
from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir


@T.prim_func
def vf_segment(A: T.Tensor((256,), "float32"), C: T.Tensor((256,), "float32")):
    with T.task("t0", grid=(1,), core_type="AIV"):
        src = T.alloc.ub((256,), "float32")
        dst = T.alloc.ub((256,), "float32")
        tmp = T.alloc.reg((256,), "float32")
        T.copy(A[0], src)
        with T.vf(vf_id="seg0", has_barrier=False):
            T.vinst.vlds(tmp, src)
            T.vinst.vadds(tmp, tmp, scalar=1.0)
            T.vinst.vsts(dst, tmp)
        T.copy(dst, C[0])


def _vf_op():
    task = dsl_to_mir(vf_segment).funcs[0].body[0]
    return next(n for n in task.body if getattr(n, "op", None) == "ts.vf")


@T.prim_func
def vf_segment_with_placeholder(A: T.Tensor((256,), "float32"), C: T.Tensor((256,), "float32")):
    with T.task("t0", grid=(1,), core_type="AIV"):
        src = T.alloc.ub((256,), "float32")
        dst = T.alloc.ub((256,), "float32")
        tmp = T.alloc.reg((256,), "float32")
        T.copy(A[0], src)
        with T.vf(vf_id="seg_placeholder", has_barrier=False):
            T.vinst.vlds(tmp, src)
            T.vinst.vplaceholder(tmp, tmp, source_op="VCADD", source_api="ReduceSum", reason="reduce_sum_not_in_vfsimulator")
            T.vinst.vsts(dst, tmp)
        T.copy(dst, C[0])


def _vf_placeholder_op():
    task = dsl_to_mir(vf_segment_with_placeholder).funcs[0].body[0]
    return next(n for n in task.body if getattr(n, "op", None) == "ts.vf")


def test_vinst_enum_contains_vfsimulator_isa():
    assert VInst.from_str("vadds") is VInst.VADDS
    assert VInst.VLDS.is_load and VInst.VSTS.is_store
    assert VInst.VADD.is_compute
    assert {
        "VLDS", "VSTS", "VABS", "VADD", "VADDS", "VAND", "VCADD", "VCGMAX", "VCMAX",
        "VCMIN", "VCMP_EQ", "VCMP_GE", "VCMP_GT", "VCMP_LE", "VCMP_LT", "VCVT_F16_TO_F32", "VCVT_F32_TO_F16", "VCVT_F32_TO_S32",
        "VCVT_S32_TO_F32", "VDIV", "VDUP", "VEXP", "VMAX", "VMAXS", "VMIN", "VMINS",
        "VMUL", "VMULS", "VSEL", "VSHLS", "VSHRS", "VSUB", "VPLACEHOLDER",
    }.issubset({inst.value for inst in VInst})
    assert VInst.VPLACEHOLDER.is_placeholder


def test_vinst_rejects_unknown_instruction():
    with pytest.raises(ValueError):
        VInst.from_str("unknown_inst")


def test_vf_segment_lowers_to_single_ts_vf_op():
    op = _vf_op()
    assert op.op == "ts.vf"
    segment = op.attrs["_vf_root"]
    assert op.attrs["_vf_config"] == {"vf_id": "seg0", "has_barrier": False}
    # Flat body: VLDS -> VADDS -> VSTS.
    assert [n.inst for n in segment.body] == [VInst.VLDS, VInst.VADDS, VInst.VSTS]


def test_vf_external_operands_isolate_register_temporaries():
    op = _vf_op()
    # Only the UB src (live-in) and UB dst (live-out) are external; the REG tmp is internal.
    assert [v.name for v in op.inputs] == ["src"]
    assert [v.name for v in op.outputs] == ["dst"]
    assert [e.kind.value for e in op.effects] == ["read", "write"]


def _install_fake_vfsimulator(monkeypatch):
    fake = types.ModuleType("vfsimulator")

    class VfSimInst:
        def __init__(self, op, src, dst, form=None, config=None):
            self.op = op
            self.src = src
            self.dst = dst

        def to_payload(self):
            return {"type": "inst", "op": self.op, "src": self.src, "dst": self.dst}

    class VfSimLoop:
        def __init__(self, count, unroll, body, name=None):
            self.count = count
            self.unroll = unroll
            self.body = body
            self.name = name

        def to_payload(self):
            return {
                "type": "loop",
                "count": self.count,
                "unroll": self.unroll,
                "body": [node.to_payload() for node in self.body],
                "name": self.name,
            }

    class VfSimProgram:
        def __init__(self, body, dtype, params, config, values):
            self.values = values
            self.body = body
            self.dtype = dtype
            self.params = params
            self.config = config

        def to_payload(self):
            return {
                "dtype": self.dtype,
                "params": self.params,
                "config": self.config,
                "program": [node.to_payload() for node in self.body],
            }

    from vfsimulator import VfSimValue, StorageKind
    fake.VfSimValue = VfSimValue
    fake.StorageKind = StorageKind
    fake.VfSimInst = VfSimInst
    fake.VfSimLoop = VfSimLoop
    fake.VfSimProgram = VfSimProgram
    monkeypatch.setitem(sys.modules, "vfsimulator", fake)


def test_vf_program_operand_naming_and_dtype(monkeypatch):
    from core.backend.vf_costmodel.entity import VfInstEntity, VfSegmentEntity
    from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program, vf_segment_to_entity

    _install_fake_vfsimulator(monkeypatch)
    segment = _vf_op().attrs["_vf_root"]
    entity = vf_segment_to_entity(segment)
    assert isinstance(entity, VfSegmentEntity)
    assert isinstance(entity.body[0], VfInstEntity)
    assert entity.dtype == "fp32"

    program = vf_ir_to_vfsim_program(entity)
    payload = program.to_payload()
    assert payload["dtype"] == "fp32"
    assert payload["config"]["has_barrier"] is False
    ops = payload["program"]
    assert ops[0] == {"type": "inst", "op": "VLDS", "src": ["src"], "dst": ["tmp"]}
    assert ops[1] == {"type": "inst", "op": "VADDS", "src": ["tmp", "1.0"], "dst": ["tmp"]}
    assert ops[2] == {"type": "inst", "op": "VSTS", "src": ["tmp"], "dst": ["dst"]}


def test_vf_placeholder_is_recorded_but_filtered_from_vfsim(monkeypatch):
    from core.backend.vf_costmodel.vf_program import collect_vf_placeholders, vf_ir_to_vfsim_program

    _install_fake_vfsimulator(monkeypatch)
    segment = _vf_placeholder_op().attrs["_vf_root"]
    placeholders = collect_vf_placeholders(segment)
    assert placeholders == [
        {
            "inst": "VPLACEHOLDER",
            "source_op": "VCADD",
            "reason": "reduce_sum_not_in_vfsimulator",
            "loop_stack": [],
            "source_api": "ReduceSum",
        }
    ]
    payload = vf_ir_to_vfsim_program(segment).to_payload()
    assert [node["op"] for node in payload["program"]] == ["VLDS", "VSTS"]


def test_vf_a5_predicate_setup_is_filtered_from_data_path_simulator(monkeypatch):
    from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program

    _install_fake_vfsimulator(monkeypatch)
    segment = VfSegment(body=[
        VfInstOp(inst=VInst.VMASK),
        VfInstOp(inst=VInst.VADD),
    ])

    payload = vf_ir_to_vfsim_program(segment).to_payload()
    assert [node["op"] for node in payload["program"]] == ["VADD"]


def test_vf_predict_resolves_out_dir_and_forwards_trace_path(monkeypatch, tmp_path):
    from core.arch import load_arch_config
    from core.backend.vf_costmodel.vf_program import predict_vf_latency_from_ir

    _install_fake_vfsimulator(monkeypatch)
    captured = {}

    def predict_from_program(program, *, out_dir, model, dump_trace_path):
        captured.update(
            out_dir=out_dir,
            model=model,
            dump_trace_path=dump_trace_path,
            max_cycles=program.params["max_cycles"],
        )
        return {"cycles": 1}

    sys.modules["vfsimulator"].predict_from_program = predict_from_program
    monkeypatch.chdir(tmp_path)
    arc_config = load_arch_config("950PR_9599")
    result = predict_vf_latency_from_ir(
        _vf_op().attrs["_vf_root"],
        arc_config,
        out_dir="vf-output",
        dump_trace_path="vf-trace.json",
    )

    assert result.cycles == 1
    assert Path(captured["out_dir"]).is_absolute()
    assert Path(captured["out_dir"]) == tmp_path / "vf-output"
    assert captured["dump_trace_path"] == "vf-trace.json"
    assert captured["model"] == "mainline"
    assert captured["max_cycles"] == math.ceil(20_000 * arc_config.clock_freq)


def _vf_event() -> Event:
    op = _vf_op()
    return Event(
        id=0,
        op_code=TileOpCode.VF_BEGIN,
        resource=ResourceId(CoreUnit.VEC, cv_group=0, lane=0),
        duration_model_key="VF",
        attrs=op.attrs,
    )


def test_vf_binding_reuses_only_unbound_indices():
    root = _vf_op().attrs["_vf_root"]
    root.body[0].src[0].attrs["region"] = {"offsets": ["row * (2 + 3)"]}
    root.body[-1].dst[0].attrs["region"] = {"offsets": ["row + tile"]}
    root.body = [VfLoopOp(count="sizes[0]", name="row", body=root.body)]
    env = {"row": 32, "sizes": [4]}

    def bind():
        return duration_provider.vf_segment_to_entity(duration_provider._bind_vf_segment(root, env))

    first = bind()
    assert first.body[0].count == 4
    assert first.values["src"].offsets == ("row * 5",)
    assert first.values["dst"].offsets == ("row + tile",)
    hits = duration_provider._unbound_vf_index.cache_info().hits
    env["tile"] = 7
    env["sizes"][0] = 8
    second = bind()
    assert second.body[0].count == 8
    assert second.values["src"].offsets == ("row * 5",)
    assert second.values["dst"].offsets == ("row + 7",)
    assert duration_provider._unbound_vf_index.cache_info().hits > hits


def test_vf_index_uses_bindings_from_dict_subclass():
    class Env(dict):
        def __iter__(self):
            return iter(())

    root = _vf_op().attrs["_vf_root"]
    root.body[0].src[0].attrs["region"] = {"offsets": ["row + tile"]}
    segment = duration_provider._bind_vf_segment(root, Env(tile=7))
    assert segment.body[0].src[0].attrs["region"]["offsets"] == ["row + 7"]


def test_vf_costmodel_requires_vfsimulator_by_default(monkeypatch):
    import core.backend.evaluation.duration_provider as cost_model

    def _missing_vfsimulator(*args, **kwargs):
        raise ImportError("vfsimulator is not installed")

    monkeypatch.setattr(cost_model, "predict_vf_latency", _missing_vfsimulator)
    provider = MirCostModelDurationProvider(
        resolve_backend(BackendConfig(
            target=BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=1),
            eval_config=EvalConfig(),
        ))
    )

    with pytest.raises(RuntimeError, match="vfsimulator"):
        provider.estimate(_vf_event())


def test_vf_costmodel_default_artifacts_stay_in_workspace_output(monkeypatch):
    import core.backend.evaluation.duration_provider as cost_model
    from core.backend.tile_op_costmodel.entity import TileOpLatency

    captured = {}

    def predict(*args, **kwargs):
        captured.update(kwargs)
        return TileOpLatency(latency=1.0, cycles=1, unit_latency={CoreUnit.VEC: 1.0})

    monkeypatch.setattr(cost_model, "predict_vf_latency", predict)
    provider = MirCostModelDurationProvider(
        resolve_backend(BackendConfig(
            target=BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=1),
            eval_config=EvalConfig(),
        ))
    )
    provider.estimate(_vf_event())

    assert captured["out_dir"] == "output/vfsimulator"


def test_vf_costmodel_fallback_is_explicit(monkeypatch):
    import core.backend.evaluation.duration_provider as cost_model

    def _missing_vfsimulator(*args, **kwargs):
        raise ImportError("vfsimulator is not installed")

    monkeypatch.setattr(cost_model, "predict_vf_latency", _missing_vfsimulator)
    provider = MirCostModelDurationProvider(
        resolve_backend(BackendConfig(
            target=BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=1),
            eval_config=EvalConfig(allow_vf_fallback=True),
        ))
    )

    result = provider.estimate(_vf_event())

    assert result.cycles == 3
    assert result.latency > 0
    assert result.unit_latency == {CoreUnit.VEC: result.latency}
    assert result.costmodel == {
        "tileop": "VF",
        "model": "fallback_inst_count_not_for_accuracy",
        "status": "approximation",
        "fallback": True,
    }


def test_vf_costmodel_falls_back_for_missing_instruction_form(monkeypatch):
    import core.backend.evaluation.duration_provider as cost_model

    def _unsupported_form(*args, **kwargs):
        raise KeyError("Instruction form not found: op=VCMP_LT, form=fp32, dtype=fp32")

    monkeypatch.setattr(cost_model, "predict_vf_latency", _unsupported_form)
    provider = MirCostModelDurationProvider(
        resolve_backend(BackendConfig(
            target=BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=1),
            eval_config=EvalConfig(allow_vf_fallback=True),
        ))
    )

    result = provider.estimate(_vf_event())
    assert result.costmodel["fallback"] is True
    assert "VCMP_LT" in result.costmodel["reason"]


def test_vf_costmodel_falls_back_for_unsupported_semantic_form(monkeypatch):
    import core.backend.evaluation.duration_provider as cost_model

    def _unsupported_form(*args, **kwargs):
        raise ValueError(
            "Unsupported semantic form VSTS.s8; expected one of ['fp16', 'fp32']"
        )

    monkeypatch.setattr(cost_model, "predict_vf_latency", _unsupported_form)
    provider = MirCostModelDurationProvider(
        resolve_backend(BackendConfig(
            target=BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=1),
            eval_config=EvalConfig(allow_vf_fallback=True),
        ))
    )

    result = provider.estimate(_vf_event())
    assert result.costmodel["fallback"] is True
    assert "VSTS.s8" in result.costmodel["reason"]
