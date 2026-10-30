"""IR query output policy must suppress collection without changing prediction."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common import BackendType
from core.common.backend_config import BackendConfig, resolve_backend
from core.backend.tile_op_costmodel.tile_op_registry import reset_tile_op_cache
from core.pipeline.basic_operator import OutputOptions
from core.pipeline.kernel_launch import finalize_kernel_launch_overhead
from core.pipeline.triton.ttir_to_eng_sim import ttir_to_eng_sim
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim
from ops.theo.common.adaptors.ttir.ttir_utils import TTIRExtraParam
from core.frontend.adaptor.hivm.hivm_utils import HIVMExtraParam


@pytest.mark.parametrize('kind', ['ttir', 'hivm'])
@pytest.mark.parametrize('policy', ['query', 'analysis', 'exports', 'legacy'])
def test_output_policy_forwarding(kind, policy):
    output = {
        'query': OutputOptions(retain_trace=False, collect_pipe_utilization=False),
        'analysis': OutputOptions(retain_trace=True, collect_pipe_utilization=True),
        'exports': OutputOptions(retain_trace=False, collect_pipe_utilization=False,
                                 export_event_trace=True, export_pipe_utilization=True),
        'legacy': None,
    }[policy]
    param = SimpleNamespace(output=output, fast_mode=False)
    module = SimpleNamespace(funcs=[])
    path = 'core.pipeline.triton.ttir_to_eng_sim' if kind == 'ttir' else 'core.pipeline.hivm.hivm_to_eng_sim'
    func = ttir_to_eng_sim if kind == 'ttir' else hivm_to_eng_sim
    with patch(path + '.build_mir_from_' + kind, return_value=module), patch(path + '.mir_module_to_eng_sim') as evaluate:
        func('unused', object(), param=param)
    opts = evaluate.call_args.kwargs
    expected = {'query': (False, False, False), 'analysis': (True, True, False),
                'exports': (True, True, True), 'legacy': (True, True, True)}[policy]
    assert tuple(opts[k] for k in ('retain_trace', 'collect_pipe_utilization', 'collect_debug_timeline')) == expected
    assert not opts.get('fast_mode', False)


@pytest.mark.parametrize('kind', ['ttir', 'hivm'])
def test_real_ir_query_omits_details_and_preserves_latency(kind):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.from_value('910B1'))))
    func, param_cls = (ttir_to_eng_sim, TTIRExtraParam) if kind == 'ttir' else (hivm_to_eng_sim, HIVMExtraParam)
    results = []
    for detailed in (False, True):
        reset_tile_op_cache()
        param = param_cls(output=OutputOptions(retain_trace=detailed,
            collect_pipe_utilization=detailed, retain_debug_timeline=detailed))
        result = func(IR[kind], backend, param=param)
        finalize_kernel_launch_overhead(result, BackendType.ENG)
        results.append(result)
    query, analysis = results
    assert query.latency > 0
    for field in ('latency', 'kernel_body_latency', 'kernel_launch_overhead', 'aic_cycles', 'aiv_cycles', 'data_transfer'):
        assert getattr(query, field) == getattr(analysis, field)
    assert query.trace == []
    assert query.pipe_utilization == []
    assert 'subtask_edges' not in query.tuning_result['schedule']
    assert analysis.trace
    assert analysis.pipe_utilization
    assert 'subtask_edges' in analysis.tuning_result['schedule']


IR = {
    'ttir': """module {
  tt.func public @add(%arg0: tensor<128x!tt.ptr<f32>>, %arg1: tensor<128x!tt.ptr<f32>>) {
    %value = tt.load %arg0 : tensor<128x!tt.ptr<f32>>
    %other = tt.load %arg1 : tensor<128x!tt.ptr<f32>>
    %result = arith.addf %value, %other : tensor<128xf32>
    tt.store %arg1, %result : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
""",
    'hivm': """module {
  func.func @add(%arg0: memref<128xf32, #hivm.address_space<gm>>, %arg1: memref<128xf32, #hivm.address_space<gm>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : i64
    %c512 = arith.constant 512 : i64
    %input = hivm.hir.pointer_cast(%c0) : memref<128xf32, #hivm.address_space<ub>>
    %output = hivm.hir.pointer_cast(%c512) : memref<128xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%arg0 : memref<128xf32, #hivm.address_space<gm>>) outs(%input : memref<128xf32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.vadd ins(%input, %input : memref<128xf32, #hivm.address_space<ub>>, memref<128xf32, #hivm.address_space<ub>>) outs(%output : memref<128xf32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%output : memref<128xf32, #hivm.address_space<ub>>) outs(%arg1 : memref<128xf32, #hivm.address_space<gm>>)
    return
  }
}
""",
}
