"""Public scalar bindings and inline affine maps must reach execution."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.static_expr import eval_static_expr
from core.frontend.adaptor.hivm.hivm_parser import parse_arith_operation
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim


def backend():
    return resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))


@pytest.mark.parametrize('groups', [0, 1, 3])
def test_public_pipeline_binds_scalars_without_mutating_param(groups):
    source = Path('examples/api/operator_api/hivm_examples/hivm_code/runtime_control.hivm.mlir').read_text()
    param = SimpleNamespace(input_dict={'%arg1': 2}, tensor_data={'arg0': [1, 3, 2]}, fast_mode=True)
    result = hivm_to_eng_sim(source, backend(), dynamic_shape={'%arg1': groups}, param=param)
    assert result.data_transfer.get('GM_2_UB', 0) == sum([1, 3, 2][:groups]) * 128 * 2
    assert param.input_dict == {'%arg1': 2}


@pytest.mark.parametrize('x', [-17, 0, 2040, 2048])
@pytest.mark.parametrize('named', [False, True])
def test_affine_min_max_apply_inline_and_named(x, named):
    b = HIVMToIrBuilder('', SimpleNamespace(), backend())
    b.scalar_expr_registry['%x'] = 'x'
    maps = [('affine.max', '()[s0] -> (2048, s0)', '%x', '%a'),
            ('affine.min', '()[s0, s1] -> (s1 + 64, s0)', '%a, %x', '%b'),
            ('affine.apply', '()[s0, s1] -> ((s0 - s1 + 15) floordiv 16)', '%b, %x', '%c')]
    for i, (op, spec, inputs, result) in enumerate(maps):
        b.affine_maps[f'#map{i}'] = spec
        map_text = f'#map{i}' if named else f'affine_map<{spec}>'
        info = parse_arith_operation(f'{result} = {op} {map_text}()[{inputs}]')
        b._parse_arith_instruction(info)
    expected = (min(x + 64, max(2048, x)) - x + 15) // 16
    assert eval_static_expr(b.scalar_expr_registry['%c'], {'x': x}) == expected
