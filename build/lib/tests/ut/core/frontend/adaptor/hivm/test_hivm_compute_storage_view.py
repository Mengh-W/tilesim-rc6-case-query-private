"""Logical M/K/N views must not merge distinct double-buffer slots."""
from types import SimpleNamespace
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.tile_op_enum import TileOpCode
from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.evaluator import EventEvaluator
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm


SOURCE = '''module {
func.func @bank_aic(%gm: memref<4x4xi8, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIC>} {
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %c2 = arith.constant 2 : index
 %c3 = arith.constant 3 : index
 %c4 = arith.constant 4 : index
 %p0 = arith.constant 0 : i64
 %p1 = arith.constant 128 : i64
 %pb0 = arith.constant 64 : i64
 %pb1 = arith.constant 192 : i64
 %a0 = hivm.hir.pointer_cast(%p0) : memref<2x1x2x4xi8, #hivm.address_space<cbuf>>
 %a1 = hivm.hir.pointer_cast(%p1) : memref<2x1x2x4xi8, #hivm.address_space<cbuf>>
 %b0 = hivm.hir.pointer_cast(%pb0) : memref<4x4xi8, #hivm.address_space<cbuf>>
 %b1 = hivm.hir.pointer_cast(%pb1) : memref<4x4xi8, #hivm.address_space<cbuf>>
 %c = hivm.hir.pointer_cast(%p0) : memref<2x2x2x2xi32, #hivm.address_space<cc>>
 %true = arith.constant true
 scf.for %k = %c0 to %c3 step %c1 {
  %slot = arith.remui %k, %c2 : index
  %odd = arith.cmpi eq, %slot, %c1 : index
  %a = arith.select %odd, %a1, %a0 : memref<2x1x2x4xi8, #hivm.address_space<cbuf>>
  %b = arith.select %odd, %b1, %b0 : memref<4x4xi8, #hivm.address_space<cbuf>>
  hivm.hir.nd2nz ins(%gm : memref<4x4xi8, #hivm.address_space<gm>>) outs(%a : memref<2x1x2x4xi8, #hivm.address_space<cbuf>>)
  hivm.hir.nd2nz ins(%gm : memref<4x4xi8, #hivm.address_space<gm>>) outs(%b : memref<4x4xi8, #hivm.address_space<cbuf>>)
  hivm.hir.mmadL1 ins(%a, %b, %true, %c4, %c4, %c4 : memref<2x1x2x4xi8, #hivm.address_space<cbuf>>, memref<4x4xi8, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%c : memref<2x2x2x2xi32, #hivm.address_space<cc>>)
 }
 return
}
}'''


class Durations:
    def estimate(self, event):
        duration = {TileOpCode.COPY: 10.0, TileOpCode.GEMM: 20.0}.get(event.op_code, 0.0)
        return DurationResult(latency=duration)


def run(source):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    module = build_mir_from_hivm(source, SimpleNamespace(), backend)
    from core.backend.planning import DefaultExecutionPlanner
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(module.funcs[0])
    evaluator = EventEvaluator(duration_provider=Durations(), execution_plan=plan, retain_events=True, retain_trace=True)
    result = evaluator.run_func(module.funcs[0])
    return evaluator, result


@pytest.mark.parametrize('single_bank', [False, True])
def test_next_bank_can_load_but_reused_bank_waits_for_reader(single_bank):
    source = SOURCE.replace('%odd, %a1, %a0', '%true, %a0, %a0') if single_bank else SOURCE
    evaluator, result = run(source)
    copies = [e for e in result.events if e.op_code == TileOpCode.COPY]
    gemms = [e for e in result.events if e.op_code == TileOpCode.GEMM]
    assert len(copies) == 6 and len(gemms) == 3
    # Logical GEMM shapes remain 4x4, independent of the NZ storage view.
    assert gemms[0].reads[0].sizes == (4, 4)
    assert copies[0].writes[0].sizes == (2, 1, 2, 4)
    timing = evaluator._timings
    if single_bank:
        assert timing[copies[2].id].start >= timing[gemms[0].id].end
    else:
        assert timing[copies[2].id].start < timing[gemms[0].id].end
        assert not any(p.event_id == gemms[0].id and p.kind.value == 'war' for p in copies[2].predecessors)
    assert timing[copies[4].id].start >= timing[gemms[0].id].end
    for i, gemm in enumerate(gemms):
        assert timing[gemm.id].start >= max(timing[e.id].end for e in copies[2*i:2*i+2])


def test_unresolved_storage_offsets_stay_conservative():
    from dataclasses import replace
    evaluator, result = run(SOURCE)
    gemm = next(e for e in result.events if e.op_code == TileOpCode.GEMM)
    region = gemm.reads[0]
    unknown = replace(region, attrs={'hivm_dependency_view': {'offsets': ('unknown', 0, 0, 0), 'sizes': (2, 1, 2, 4)}})
    assert evaluator._offset_key(unknown) is None
    assert evaluator._may_overlap_same_storage(unknown, region)


def test_logical_reshape_keeps_subview_producer_dependency():
    source = SOURCE.replace(
        '  %a = arith.select %odd, %a1, %a0 : memref<2x1x2x4xi8, #hivm.address_space<cbuf>>',
        '  %a = memref.subview %a0[0, 0, 0, 0] [2, 1, 2, 4] [1, 1, 1, 1] : memref<2x1x2x4xi8, #hivm.address_space<cbuf>> to memref<2x1x2x4xi8, #hivm.address_space<cbuf>>',
    )
    evaluator, result = run(source)
    copies = [e for e in result.events if e.op_code == TileOpCode.COPY]
    gemms = [e for e in result.events if e.op_code == TileOpCode.GEMM]
    for i, gemm in enumerate(gemms):
        load = copies[2*i]
        assert gemm.reads[0].storage_key == load.writes[0].storage_key
        assert any(p.event_id == load.id and p.kind.value == 'raw' for p in gemm.predecessors)
        assert evaluator._timings[gemm.id].start >= evaluator._timings[load.id].end
