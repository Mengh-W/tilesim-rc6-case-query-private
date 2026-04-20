# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""
Regression tests for intra-core set_flag/wait_flag key consistency.
"""

from core.backend.engineering_costmodel.evaluation.by_rule_pipeline.pipe_manager import PipeManager
from core.common.entity import CoreUnit


def test_intra_wait_uses_dst_key_time():
    pm = PipeManager()
    pm.update_core_index(0)

    # src pipe is earlier, dst pipe currently later.
    pm.update_pipe([CoreUnit.AIV_MTE2], 100.0)
    pm.update_pipe([CoreUnit.VEC], 180.0)

    # set_flag semantics: src completion time should unblock dst.
    pm.set_unit_flag(CoreUnit.AIV_MTE2, CoreUnit.VEC, "f0")
    wait_time = pm.wait_unit_flag(CoreUnit.AIV_MTE2, CoreUnit.VEC, "f0")

    assert wait_time == 100.0


def test_intra_wait_fallback_to_dst_pipe_time_when_flag_missing():
    pm = PipeManager()
    pm.update_core_index(0)
    pm.update_pipe([CoreUnit.VEC], 77.0)

    wait_time = pm.wait_unit_flag(CoreUnit.AIV_MTE2, CoreUnit.VEC, "missing_flag")
    assert wait_time == 77.0
