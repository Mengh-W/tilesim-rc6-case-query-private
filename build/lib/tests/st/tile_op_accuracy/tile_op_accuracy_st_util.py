# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import pandas as pd
from pathlib import Path

from core.arch import ArchName, load_arch_config
from core.backend.tile_op_costmodel import (
    TileEntity,
    TileOpContext,
    TileOpEntity,
    TileOpModelType,
    predict_tileop,
)
from core.common.entity import DType, MemLoc, TileFormat
from core.common.output_path import get_report_path
from core.common.tile_op_enum import TileOpCode

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_file_path(path: str) -> str:
    p = Path(path)
    if p.exists():
        return str(p)
    import inspect
    for frame in inspect.stack()[1:]:
        fp = Path(frame.filename).resolve()
        if "tests/st" in fp.as_posix():
            candidate = (fp.parent / p).resolve()
            if candidate.exists():
                return str(candidate)
    candidate = (_REPO_ROOT / p).resolve()
    return str(candidate)

def _shape_convert(shape: str) -> list[int]:
    if not isinstance(shape, str):
        return []
    shape = shape.strip().replace('"', '').replace("[", "").replace("]", "")
    return [int(x) for x in shape.split(',')]


def _tile_from_row(row, prefix: str) -> TileEntity:
    return TileEntity(
        magic=row[f"{prefix}_magic"],
        raw_magic=row[f"{prefix}_raw_magic"],
        shape=_shape_convert(row[f"{prefix}_shape"]),
        raw_shape=_shape_convert(row[f"{prefix}_raw_shape"]),
        data_type_str=DType.from_str(row[f"{prefix}_data_type_str"]),
        buffer_type=MemLoc.from_str(row[f"{prefix}_buffer_type"]),
        offset=_shape_convert(row[f"{prefix}_offset"]),
        tile_format=TileFormat.ND,
    )


def _tile_op_from_row(row, context: TileOpContext) -> TileOpEntity:
    return TileOpEntity(
        magic=row["magic"],
        opcode=TileOpCode.from_str(row["opcode"]),
        i_operand=[
            _tile_from_row(row, "i_operand_0"),
            _tile_from_row(row, "i_operand_1"),
        ],
        o_operand=[_tile_from_row(row, "o_operand_0")],
        context=context,
    )

def tile_op_check(
        profiling_file_path: str,
        test_case_file_path: str,
        accuracy_required: float,
        accelerator: str = None,
):
    test_case_df = pd.read_csv(_resolve_file_path(test_case_file_path))
    result_df = pd.read_csv(_resolve_file_path(profiling_file_path))
    arch_config = load_arch_config(ArchName.N910B1)
    context = TileOpContext(
        arc_config=arch_config,
        core_num=1,
        barrier=False,
        enable_small_pkt_bw=True,
    )

    comp_res = []
    test_case_dict = {
        row["test_case"]: _tile_op_from_row(row, context)
        for _, row in test_case_df.iterrows()
    }

    for _, row in result_df.iterrows():
        test_case = row["test_case"]

        if test_case not in test_case_dict:
            continue
        tile_op = test_case_dict[test_case]
        op1_shape = tile_op.i_operand[0].shape
        result = predict_tileop(
            tile_op=tile_op,
            arch=ArchName.N910B1,
            model_type=TileOpModelType.PLAIN,
        )
        tile_sim_res = result.latency

        tile_sim_accuracy = 0
        level1_accuracy = 0

        profiling = row["profiling"]
        level1 = row["level_1_predict"]

        if profiling != 'PMU Missing':
            profiling = float(profiling)
            tile_sim_accuracy = 1 - abs(tile_sim_res - profiling) / profiling

            # assert tile_sim_accuracy > accuracy_required

            if type(level1) is not str:
                level1_accuracy = 1 - abs(level1 - profiling) / profiling

        comp_res.append([test_case, op1_shape, profiling, level1, tile_sim_res, tile_sim_accuracy, level1_accuracy])

    df = pd.DataFrame(comp_res, columns=["test_case","shape", "profiling", "level_1_predict", "tile_sim_predict", "tile_sim_accuracy", "level_1_accuracy"])
    df.to_csv(get_report_path("tile_op_check_result.csv"), index=False)
