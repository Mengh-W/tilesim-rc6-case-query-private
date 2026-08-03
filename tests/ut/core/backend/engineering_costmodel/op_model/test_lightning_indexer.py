# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import pytest

from core.backend.engineering_costmodel.op_model.lightning_indexer import LightningIndexer
from core.common.entity import DType


def test_single_element_sequence_lengths_are_normalized():
    model = LightningIndexer(
        DType.BF16,
        DType.INT32,
        [[2048, 1, 2048]],
        q_len=[2048],
        kv_len=(1453,),
    )

    assert model.q_len == 2048
    assert model.kv_len == 1453


@pytest.mark.parametrize("name,value", [
    ("q_len", []),
    ("q_len", [1024, 1024]),
    ("kv_len", [1024, 2048]),
    ("kv_len", 0),
])
def test_invalid_sequence_lengths_are_rejected(name, value):
    kwargs = {name: value}

    with pytest.raises(ValueError, match=rf"LightningIndexer {name} must be"):
        LightningIndexer(DType.BF16, DType.INT32, [[2048, 1, 2048]], **kwargs)
