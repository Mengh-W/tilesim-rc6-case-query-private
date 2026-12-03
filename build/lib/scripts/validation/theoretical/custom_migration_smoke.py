from __future__ import annotations

import argparse
from dataclasses import dataclass

from core.arch import ArchName, BuiltinHardwareTarget
from core.common import DType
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


@dataclass(frozen=True)
class SmokeCase:
    name: str
    op_cls: type
    op_input: OperatorInput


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


def _empty_input() -> OperatorInput:
    return OperatorInput(
        target=BuiltinHardwareTarget(
            ARC_CONFIG.arch,
            aic_core_num=20,
            aiv_core_num=40,
        ),
        input_shapes=[],
        output_shapes=[],
        input_dtypes=[],
        output_dtypes=[],
        param=OperatorExtraParam(),
    )


def _run_case(case: SmokeCase):
    result = case.op_cls(case.op_input).run()
    print(
        f"{case.name:16s} latency={result.latency:.6f} "
        f"aiv={result.aiv_time:.6f} aic={result.aic_time:.6f} "
        f"transfer={result.data_transfer}"
    )
    if result.latency <= 0:
        raise AssertionError(f"{case.name} returned non-positive latency")


def _run_fast():
    for op_cls in [TheoHcPre, TheoHcPreTriton, TheoHcPostTriton, TheoHcTilelang, TheoHcUnfused]:
        _run_case(SmokeCase(op_cls.__name__, op_cls, _hc_input()))

    mrope_dyn = {"S": 200, "H": 4096, "D": 256, "Q_N": 32, "K_N": 2, "dtype": DType.BF16}
    matmul_dyn = {"N": 768, "N_3": 768 * 3, "D": 128, "half_D": 64, "Q_N": 16, "K_N": 2, "dtype": DType.BF16}
    print(f"{'TheoMropeGolden':16s} lowered_ops={len(dsl_to_mir(mrope_golden, mrope_dyn).funcs[0].body)}")
    print(f"{'TheoMatMulMrope':16s} lowered_ops={len(dsl_to_mir(matmul_split_mrope, matmul_dyn).funcs[0].body)}")


def _run_full():
    _run_fast()
    for op_cls in [TheoMropeGolden, TheoMatMulMrope]:
        _run_case(SmokeCase(op_cls.__name__, op_cls, _empty_input()))


def main():
    parser = argparse.ArgumentParser(description="Run migrated custom theoretical op smoke checks.")
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    args = parser.parse_args()
    if args.mode == "full":
        _run_full()
    else:
        _run_fast()


if __name__ == "__main__":
    main()
