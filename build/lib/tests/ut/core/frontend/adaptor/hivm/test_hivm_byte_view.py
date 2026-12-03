"""Byte views must preserve workspace aliases and their typed result shape."""
from types import SimpleNamespace

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import DType
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.frontend.adaptor.hivm import gm_address, local_address


def builder(space='gm', function='flex_mix_aic'):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))
    b = HIVMToIrBuilder('', SimpleNamespace(), backend)
    b.current_func_name = function
    b._gm_parameter_names = {'%arg2'}
    b.tensor_registry['%arg2'] = b._parse_memref_to_tensor(
        f'memref<?xi8, #hivm.address_space<{space}>>', '%arg2')
    return b


@pytest.mark.parametrize('space', ['gm', 'ub'])
def test_byte_view_collapse_and_dynamic_extent(space):
    b = builder(space)
    b.scalar_expr_registry['%rows'] = 'rows'
    b.scalar_expr_registry['%shift'] = 'shift'
    mem = f'#hivm.address_space<{space}>'
    b._parse_assignment(f'%view = memref.view %arg2[%shift][%rows] : memref<?xi8, {mem}> to memref<?x64xf32, {mem}>')
    t = b.tensor_registry['%view']
    assert t.shape == ['rows', 64]
    assert t.dtype == DType.FP32
    b._handle_memref_reshape('%flat', f'memref.collapse_shape %view [[0, 1]] : memref<?x64xf32, {mem}> into memref<?xf32, {mem}>')
    flat = b.tensor_registry['%flat']
    if space == 'gm':
        physical = gm_address.descriptor(flat)
        assert physical['gm_allocation'] == 'flex:%arg2'
        assert physical['gm_base_offset'] == 'shift'
        assert physical['byte_strides'] == [4]
    else:
        physical = local_address.descriptor(flat)
        assert physical['root'] == '%arg2'
        assert physical['byte_offset'] == 'shift'
        assert physical['strides'] == [4]


def test_workspace_alias_across_mix_functions_and_reinterpret():
    descriptors = []
    mem = '#hivm.address_space<gm>'
    for function in ['flex_mix_aic', 'flex_mix_aiv']:
        b = builder(function=function)
        b._handle_memref_view('%view', f'memref.view %arg2[16384][] : memref<?xi8, {mem}> to memref<64x64xf32, {mem}>')
        assert b.tensor_registry['%view'].shape == [64, 64]
        b._handle_memref_reinterpret_cast('%cast', f'memref.reinterpret_cast %view to offset: [3], sizes: [4], strides: [1] : memref<64x64xf32, {mem}> to memref<4xf32, {mem}>')
        physical = gm_address.descriptor(b.tensor_registry['%cast'])
        assert physical['gm_base_offset'] == 16384
        assert physical['gm_byte_offset'] == 12
        descriptors.append(physical)
    assert descriptors[0] == descriptors[1]


def test_byte_view_rejects_missing_dynamic_size():
    b = builder()
    with pytest.raises(ValueError, match='dynamic size count'):
        b._handle_memref_view('%v', 'memref.view %arg2[0][] : memref<?xi8, #hivm.address_space<gm>> to memref<?xf32, #hivm.address_space<gm>>')
