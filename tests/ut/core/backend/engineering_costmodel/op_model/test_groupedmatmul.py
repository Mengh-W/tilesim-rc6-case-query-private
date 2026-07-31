# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.backend.engineering_costmodel.op_model.groupedmatmul import GroupedMatmul
from core.common.entity import DType


def test_none_group_list_type_uses_default():
    model = GroupedMatmul(
        DType.BF16,
        DType.BF16,
        group_list_type=None,
        group_list=[2, 4],
        group_type=0,
    )

    assert model.groupListType == 1


def test_explicit_group_list_type_is_preserved():
    model = GroupedMatmul(
        DType.BF16,
        DType.BF16,
        group_list_type=0,
        group_list=[2, 4],
        group_type=0,
    )

    assert model.groupListType == 0
