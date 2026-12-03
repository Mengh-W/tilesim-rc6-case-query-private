"""Vector timing formulas and runtime observation contracts."""
import math

import pytest

from core.arch.loader import load_arc_config
from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
from core.arch.performance.vector import ConfiguredVectorPredictor, VectorRequest
from core.common.entity import CycleType, DType, VecOpType


@pytest.fixture(scope='module')
def arc():
    return load_arc_config('910B1')


def yaml_predictor(arc):
    return ConfiguredVectorPredictor(arc.performance_models['vector'], {}, {},
                                     arc.aiv_clock_freq, states=arc.vec_state_dict)


@pytest.mark.parametrize('cycle_type', list(CycleType))
def test_linear_formula_is_independent_of_observation_metadata(cycle_type):
    cycles = PERFORMANCE_FUNCTIONS.evaluate('linear_repeat_v1', {
        'repeat': 2, 'cycle_type': cycle_type.value, 'partial_last_repeat': True,
        'active_elements_last_repeat': 1, 'elements_per_repeat': 128,
    }, {'startup_cycles': 13, 'cycles_per_beat': 1})
    assert cycles == 15


@pytest.mark.parametrize('cycle_type,initial,updated', [
    (CycleType.COMPUTING_CYCLES, 2, 6),
    (CycleType.COMPLETION_CYCLES, 15, 26),
    (CycleType.HEAD_CYCLES, 28, 46),
])
def test_issue_completion_and_head_follow_one_parameter_set(cycle_type, initial, updated):
    completion = {'model': 'linear_repeat_v1', 'startup_cycles': 13, 'cycles_per_beat': 1}
    predictor = ConfiguredVectorPredictor({'intrinsics': {'VMULS': {'FP16': {
        'completion_cycles': completion,
    }}}}, {}, {}, 1850)
    request = VectorRequest(VecOpType.VMULS, DType.FP16, cycle_type, repeat=2)
    assert predictor.predict(request).cycles == initial
    completion.update(startup_cycles=20, cycles_per_beat=3)
    assert predictor.predict(request).cycles == updated


@pytest.mark.parametrize('dtype', [DType.FP16, DType.FP32])
def test_910b1_recalibration_preserves_910b3_leaky_relu_approximation(dtype):
    from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import predict_cce_cycles
    from core.backend.tile_op_costmodel.entity import CceInst
    from core.common.vinst import VInst

    config = load_arc_config('910B3')
    leaky = CceInst(VInst.VLRELU, dtype=dtype, repeat=3)
    relu = CceInst(VInst.RELU, dtype=dtype, repeat=3)
    # This preserves pre-existing behavior, not a 910B3 calibration claim.
    assert predict_cce_cycles(config, [leaky], barrier=True).cycles == pytest.approx(
        predict_cce_cycles(config, [relu], barrier=True).cycles)


def test_pipe_barrier_observes_all_producer_deadlines():
    from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import predict_cce_cycles
    from core.backend.tile_op_costmodel.entity import CceInst
    from core.common.vinst import VInst

    config = load_arc_config('910B1')
    config.performance_models['vector'] = {}
    config.performance._vector = ConfiguredVectorPredictor({'intrinsics': {
        'VMULS': {'FP32': {'completion_cycles': {
            'model': 'linear_repeat_v1', 'startup_cycles': 49, 'cycles_per_beat': 1},
            'pipe_barrier_cycles': 20}},
        'VECTOR_DUP': {'FP32': {'completion_cycles': {
            'model': 'linear_repeat_v1', 'startup_cycles': 9, 'cycles_per_beat': 1},
            'pipe_barrier_cycles': 2}},
    }}, {}, {}, 1850)
    slow = CceInst(VInst.VMULS, dtype=DType.FP32, repeat=1)
    fast = CceInst(VInst.VECTOR_DUP, dtype=DType.FP32, repeat=1)
    barrier = CceInst(VInst.PIPE_BARRIER)
    assert predict_cce_cycles(config, [slow, fast], barrier=True).cycles == 50
    assert predict_cce_cycles(config, [slow, fast, barrier], barrier=True).cycles == 70
    assert predict_cce_cycles(config, [fast, barrier], barrier=True).cycles == 12
    assert predict_cce_cycles(config, [slow, fast, barrier, barrier], barrier=True).cycles == 70


def test_count_mask_and_final_observer_are_not_repeated_at_internal_barriers():
    from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import predict_cce_cycles
    from core.backend.tile_op_costmodel.entity import CceInst
    from core.common.vinst import VInst

    config = load_arc_config('910B1')
    begin = CceInst(VInst.SET_MASK_COUNT)
    end = CceInst(VInst.SET_MASK_NORM)
    instruction = CceInst(VInst.VMULS, dtype=DType.FP16, repeat=1)
    barrier = CceInst(VInst.PIPE_BARRIER)
    # Independent stage-ladder contract: C=8, B=16, mask=4, endpoint=2.
    assert predict_cce_cycles(config, [begin, instruction, end], barrier=True).cycles == 14
    for stages in (1, 2, 4):
        sequence = [begin, *([instruction, barrier]*stages), end]
        assert predict_cce_cycles(config, sequence, barrier=True).cycles == 6+24*stages
        assert predict_cce_cycles(config, sequence+[barrier], barrier=True).cycles == 6+24*stages
    assert predict_cce_cycles(config, [begin, end], barrier=True).cycles == 4
    assert predict_cce_cycles(config, [barrier, barrier], barrier=True).cycles == 0


@pytest.mark.parametrize('override,expected', [(None, 11), (0, 0), (16, 16)])
def test_pipe_barrier_yaml_default_and_override_do_not_read_csv(monkeypatch, override, expected):
    from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import predict_cce_cycles
    from core.backend.tile_op_costmodel.entity import CceInst
    from core.common.vinst import VInst

    config = load_arc_config('910B1')
    config.performance_models['vector'] = {}
    profile = {'completion_cycles': {
        'model': 'linear_repeat_v1', 'startup_cycles': 13, 'cycles_per_beat': 1}}
    if override is not None:
        profile['pipe_barrier_cycles'] = override
    config.performance._vector = ConfiguredVectorPredictor({
        'pipe_barrier_cycles': 11, 'intrinsics': {'VMULS': {'FP16': profile}},
    }, {}, {}, 1850)
    original = config.cce_intrinsic

    def lookup(name, *args, **kwargs):
        assert name != 'PIPE_V_DRAIN_RESTART'
        return original(name, *args, **kwargs)

    monkeypatch.setattr(config, 'cce_intrinsic', lookup)
    instruction = CceInst(VInst.VMULS, dtype=DType.FP16, repeat=1)
    barrier = CceInst(VInst.PIPE_BARRIER)
    assert predict_cce_cycles(config, [instruction], barrier=True).cycles == 14
    assert predict_cce_cycles(config, [instruction, barrier, barrier], barrier=True).cycles == 14+expected


@pytest.mark.parametrize('active,expected', [(1, 0), (16, -6), (32, -6), (33, 2),
                                             (48, -4), (80, -2), (112, 0), (127, 6), (128, 0)])
def test_signed_tail_model_including_unmeasured_interior_boundaries(active, expected):
    # Pure formula contract; these are not claimed as additional NPU measurements.
    cycles = PERFORMANCE_FUNCTIONS.evaluate('aligned_repeat_tail_v1', {
        'active_elements_last_repeat': active, 'elements_per_repeat': 128,
        'computing_cycles': 8, 'element_bytes': 2,
    }, {'granule_elements': 32, 'alignment_bytes': 32, 'unaligned_cycles': 6})
    assert cycles == expected


@pytest.mark.parametrize('name,dtype,repeat,issue,completion', [
    ('SET_CMP_MASK', DType.UINT8, 1, 1, 17),
    ('VCMPV_GT', DType.FP16, 1, 7, 10),
    ('VCMPV_GT', DType.FP16, 2, 2, 5),
    ('VCMPVS_EQ', DType.FP32, 253, 259, 262),
])
def test_state_observations_survive_removing_interval(arc, name, dtype, repeat, issue, completion):
    predictor = yaml_predictor(arc)
    for kind, expected in ((CycleType.COMPUTING_CYCLES, issue), (CycleType.COMPLETION_CYCLES, completion)):
        assert predictor.predict(VectorRequest(name, dtype, kind, repeat=repeat)).cycles == expected


@pytest.mark.parametrize('name', ['VADD', 'VDIV', 'LOG'])
def test_tail_delta_is_repeat_invariant_and_full_repeat_has_no_correction(arc, name):
    predictor = yaml_predictor(arc)
    def delta(count):
        repeat = math.ceil(count/128)
        full = predictor.predict(VectorRequest(name, DType.FP16, CycleType.COMPLETION_CYCLES, repeat=repeat)).cycles
        active = count % 128
        partial = predictor.predict(VectorRequest(name, DType.FP16, CycleType.COMPLETION_CYCLES,
            repeat=repeat, partial_last_repeat=bool(active), active_elements_last_repeat=active or None,
            elements_per_repeat=128)).cycles
        return partial-full
    assert delta(127) == pytest.approx(delta(255))
    assert delta(129) == pytest.approx(delta(257))
    assert delta(128) == delta(256) == 0
    assert delta(127)-delta(129) == pytest.approx({'VADD': 0, 'VDIV': 6, 'LOG': 3}[name], abs=0.15)


def test_unknown_tail_length_is_not_silently_treated_as_full(arc):
    with pytest.raises(ValueError, match='active tail element count'):
        yaml_predictor(arc).predict(VectorRequest('VADD', DType.FP16,
            CycleType.COMPLETION_CYCLES, partial_last_repeat=True))


def test_vector_profiles_contain_runtime_parameters_without_calibration_metadata(arc):
    entries = arc.performance_models['vector']['intrinsics']
    assert entries['LOG']['FP16']['completion_cycles']['cycles_per_beat'] == pytest.approx(4, abs=0.1)
    for dtypes in entries.values():
        for config in dtypes.values():
            assert 'tail_calibration' not in config
            assert 'cycle_models' not in config
            if 'model' in config:
                continue
            assert set(config) <= {kind.value for kind in CycleType} | {'tail_cycles', 'pipe_barrier_cycles'}
            for name, curve in config.items():
                if name == 'pipe_barrier_cycles':
                    continue
                if curve['model'] == 'linear_repeat_v1':
                    assert set(curve) == {'model', 'startup_cycles', 'cycles_per_beat'}


def test_bank_phase_is_independent_of_vector_completion(arc):
    profile = arc.vec_no_bank_conflict_intrinsics_dict[(VecOpType.VMULS, DType.FP16)]
    assert profile.bank_compute_offset == 16
    request = VectorRequest('VMULS', DType.FP16, CycleType.COMPLETION_CYCLES, no_bank_conflict=True)
    assert arc.performance.predict_vector(request).cycles == 14


@pytest.mark.parametrize('arch_name', ['910B1', '910B3'])
def test_original_calibration_tables_preserve_state_and_bank_timings(arch_name):
    arc = load_arc_config(arch_name)
    for name, dtype, computing, head, completion in (
        (VecOpType.SET_CMP_MASK, DType.UINT8, 1, 2, 17),
        (VecOpType.VCMPV_GT, DType.FP16, 1, 14, 6),
        (VecOpType.VCMPVS_EQ, DType.FP32, 1, 13, 6),
    ):
        profile = arc.vec_intrinsics_dict[(name, dtype)]
        assert profile.computing_cycles == computing
        assert profile.head_cycles == head
        assert profile.completion_cycles == completion
        assert not hasattr(profile, 'interval_cycles')
    for name, offset in ((VecOpType.VMAX, 13), (VecOpType.VSUB, 15), (VecOpType.VMULS, 16)):
        profile = arc.vec_no_bank_conflict_intrinsics_dict[(name, DType.FP16)]
        assert profile.bank_compute_offset == offset
        assert profile.computing_cycles == 1
        assert profile.head_cycles == 14


def test_micro_steps_wait_for_earliest_issued_slow_instruction_without_double_barrier(arc):
    from types import SimpleNamespace
    from core.backend.tile_op_costmodel.vector_steps import (
        intrinsic_step, pipe_barrier, steps_to_latency,
    )
    context = SimpleNamespace(arc_config=arc, evaluate_cce=True, barrier=True,
                              include_head=False, core_num=1)
    op = SimpleNamespace(context=context, i_operand=[], o_operand=[])
    steps = [intrinsic_step('div', VecOpType.VDIV, DType.FP16),
             intrinsic_step('muls', VecOpType.VMULS, DType.FP16), pipe_barrier(DType.FP16)]
    # Intrinsic DIV finishes at 21; the later MULS finishes before it.
    assert steps_to_latency(op, steps).cycles == 21
    assert steps_to_latency(op, [*steps, pipe_barrier(DType.FP16)]).cycles == 21


@pytest.mark.parametrize('name', ['VMS4V2', 'VSUBS', 'VDIVS'])
@pytest.mark.parametrize('dtype', [DType.FP16, DType.FP32, DType.FP8])
def test_unsupported_profiles_are_not_emitted_or_recovered_from_csv(arc, name, dtype):
    assert name not in arc.performance_models['vector']['intrinsics']
    # Original calibration rows remain intact but must not bypass the guard.
    assert (VecOpType(name), dtype) in arc.vec_intrinsics_dict
    for no_bank_conflict in (False, True):
        with pytest.raises(KeyError, match='unsupported by this profile'):
            arc.performance.predict_vector(VectorRequest(name, dtype,
                CycleType.COMPLETION_CYCLES, no_bank_conflict=no_bank_conflict))


@pytest.mark.parametrize('cycle_type,expected', [
    (CycleType.COMPUTING_CYCLES, 39), (CycleType.COMPLETION_CYCLES, 39), (CycleType.HEAD_CYCLES, 28),
])
def test_existing_flat_profiles_keep_their_timing_contract(arc, cycle_type, expected):
    predictor = ConfiguredVectorPredictor({'intrinsics': {'VMULS': {'FP16': {
        'model': 'linear_repeat_v1', 'startup_cycles': 35, 'cycles_per_beat': 2,
    }}}}, arc.vec_intrinsics_dict, {}, arc.aiv_clock_freq)
    assert predictor.predict(VectorRequest('VMULS', DType.FP16, cycle_type, repeat=2)).cycles == expected
