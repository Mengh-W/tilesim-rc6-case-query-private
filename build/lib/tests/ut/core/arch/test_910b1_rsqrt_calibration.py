"""Optional RSQRT calibration checks requiring external observation data."""
from copy import deepcopy
import json

import pytest
import yaml

from scripts.calibration.ascend_c_api.sync_910b1_vector_timing import (
    CALIBRATION_DIR, CONFIG_DIR, synchronized_config,
)


@pytest.fixture(scope='module')
def calibration_inputs():
    if not CALIBRATION_DIR.is_dir():
        pytest.skip(f'External Ascend C API calibration directory is unavailable: {CALIBRATION_DIR}')
    return tuple(json.loads((CALIBRATION_DIR/name).read_text()) for name in (
        'vector_tail_observations.json', 'vector_completion_observations.json',
        'vector_barrier16_observations.json', 'vector_rsqrt_observations.json'))



@pytest.mark.parametrize('missing', [False, True])
def test_rsqrt_regenerated_from_observations_instead_of_yaml(calibration_inputs, missing):
    current = yaml.safe_load((CONFIG_DIR/'vec_910B1.yaml').read_text())
    expected = deepcopy(current['vector']['intrinsics']['VRSQRT'])
    if missing:
        del current['vector']['intrinsics']['VRSQRT']
    else:
        current['vector']['intrinsics']['VRSQRT']['FP16']['completion_cycles']['startup_cycles'] = 999
    regenerated = synchronized_config(CONFIG_DIR/'vec_cycle_910B1.csv', current,
                                      *calibration_inputs)
    assert regenerated['vector']['intrinsics']['VRSQRT'] == expected



@pytest.mark.parametrize('blocked', [['FP16'], ['*']])
def test_rsqrt_regeneration_respects_unsupported_dtypes(calibration_inputs, blocked):
    current = yaml.safe_load((CONFIG_DIR/'vec_910B1.yaml').read_text())
    current['vector']['unsupported_intrinsics']['VRSQRT'] = blocked
    regenerated = synchronized_config(CONFIG_DIR/'vec_cycle_910B1.csv', current,
                                      *calibration_inputs)
    profiles = regenerated['vector']['intrinsics'].get('VRSQRT', {})
    assert set(profiles) == (set() if '*' in blocked else {'FP32'})



def test_rsqrt_generator_rejects_mixing_the_old_barrier_reference(calibration_inputs):
    current = yaml.safe_load((CONFIG_DIR/'vec_910B1.yaml').read_text())
    inputs = deepcopy(calibration_inputs)
    inputs[3]['pipe_barrier_cycles'] = 11
    with pytest.raises(ValueError, match='common 16-cycle'):
        synchronized_config(CONFIG_DIR/'vec_cycle_910B1.csv', current, *inputs)
