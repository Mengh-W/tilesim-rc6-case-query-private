from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common import BackendType, DType, OpType, op_registry
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.theo.common.mrope_custom import (
    TheoMatMulMrope,
    TheoMropeGolden,
    matmul_split_mrope,
    mrope_golden,
)
from ops.theo.common.hc_custom import (
    TheoHcPostTriton,
    TheoHcPre,
    TheoHcPreTriton,
    TheoHcTilelang,
    TheoHcUnfused,
)


ARC_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)


def _hc_input() -> OperatorInput:
    return OperatorInput(
        target=BuiltinHardwareTarget(
            ARC_CONFIG.arch,
            aic_core_num=20,
            aiv_core_num=40,
        ),
        input_shapes=[[8, 4, 128]],
        output_shapes=[],
        input_dtypes=[DType.BF16],
        output_dtypes=[],
        param=OperatorExtraParam(),
    )


@pytest.mark.parametrize(
    "op_type,op_cls",
    [
        (OpType.HcPre, TheoHcPre),
        (OpType.HcPreTriton, TheoHcPreTriton),
        (OpType.HcPostTriton, TheoHcPostTriton),
        (OpType.HcTilelang, TheoHcTilelang),
        (OpType.HcUnfused, TheoHcUnfused),
        (OpType.MropeGolden, TheoMropeGolden),
        (OpType.MatMulMrope, TheoMatMulMrope),
    ],
)
def test_custom_theoretical_ops_are_registered_in_official_folders(op_type, op_cls):
    assert op_registry.get_handler(op_type, BackendType.THEO) is op_cls


@pytest.mark.parametrize(
    "op_cls",
    [TheoHcPre, TheoHcPreTriton, TheoHcPostTriton, TheoHcTilelang, TheoHcUnfused],
)
def test_migrated_hc_custom_ops_run_theoretical_eval(op_cls):
    result = op_cls(_hc_input()).run()

    assert result.latency > 0
    assert result.aiv_time > 0 or result.aic_time > 0


def test_migrated_mrope_custom_ops_lower_to_ts_mir():
    mrope_dyn = {"S": 200, "H": 4096, "D": 256, "Q_N": 32, "K_N": 2, "dtype": DType.BF16}
    matmul_dyn = {"N": 768, "N_3": 768 * 3, "D": 128, "half_D": 64, "Q_N": 16, "K_N": 2, "dtype": DType.BF16}

    mrope_module = dsl_to_mir(mrope_golden, dynamic_shape=mrope_dyn)
    matmul_module = dsl_to_mir(matmul_split_mrope, dynamic_shape=matmul_dyn)

    assert len(mrope_module.funcs[0].body) > 0
    assert len(matmul_module.funcs[0].body) > 0
