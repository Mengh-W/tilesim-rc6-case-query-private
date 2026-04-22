# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""
Validate HIVM sync parsing and predecessor scheduling order.

Each test case validates one minimal sync behavior only:
1. cross-core sync_block_set/sync_block_wait
2. intra-core set_flag/wait_flag
"""

from core.backend.backend_entity.backend_logistic import SubTaskEntity
from core.backend.backend_entity.ir_to_entity import backend_entity_build
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.build_predecessors import (
    build_predecessors,
)
from core.common.backend_config import BackendConfig, EvalConfig, OptimConfig, OptimType
from core.common.entity import CoreType, CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.hivm.hivm_to_ir import build_ir_from_hivm
from core.frontend.ir.core.ir_logistic import ForIR, OpIR


MINI_HIVM_CROSS_CORE_SYNC_MLIR = """
func.func @toy_aic() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
  %c0_i64 = arith.constant 0 : i64
  %src_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %dst_l1 = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<cbuf>>
  hivm.hir.nd2nz ins(%src_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst_l1 : memref<16x16xf32, #hivm.address_space<cbuf>>)
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 0
  return
}

func.func @toy_aiv() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i64 = arith.constant 0 : i64
  %src_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %dst_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 0
  hivm.hir.load ins(%src_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  return
}
"""

MINI_HIVM_INTRA_CORE_SYNC_MLIR = """
func.func @toy_aiv_local() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i64 = arith.constant 0 : i64
  %src_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %dst_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  %out_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%src_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.vadd ins(%dst_ub, %dst_ub : memref<16x16xf32, #hivm.address_space<ub>>, memref<16x16xf32, #hivm.address_space<ub>>) outs(%out_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  return
}
"""

MINI_HIVM_PIPE_BARRIER_MLIR = """
func.func @toy_aiv_barrier() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i64 = arith.constant 0 : i64
  %src0_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %src1_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %dst0_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  %dst1_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%src0_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst0_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  hivm.hir.pipe_barrier[<PIPE_MTE2>]
  hivm.hir.load ins(%src1_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst1_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  return
}
"""

MINI_HIVM_PIPE_ALL_BARRIER_MLIR = """
func.func @toy_aiv_pipe_all_barrier() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i64 = arith.constant 0 : i64
  %src0_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %src1_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %dst0_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  %dst1_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  %vec0_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  %vec1_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%src0_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst0_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  hivm.hir.vadd ins(%dst0_ub, %dst0_ub : memref<16x16xf32, #hivm.address_space<ub>>, memref<16x16xf32, #hivm.address_space<ub>>) outs(%vec0_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  hivm.hir.load ins(%src1_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst1_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  hivm.hir.vadd ins(%dst1_ub, %dst1_ub : memref<16x16xf32, #hivm.address_space<ub>>, memref<16x16xf32, #hivm.address_space<ub>>) outs(%vec1_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  return
}
"""

MINI_HIVM_PARSE_BODY_KEEP_TAIL_MLIR = """
func.func @toy_parse_body_tail() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %c0_i64 = arith.constant 0 : i64
  %src_gm = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<gm>>
  %dst0_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  %dst1_ub = hivm.hir.pointer_cast(%c0_i64) : memref<16x16xf32, #hivm.address_space<ub>>
  scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
    hivm.hir.load ins(%src_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst0_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  }
  hivm.hir.pipe_barrier[<PIPE_MTE2>]
  hivm.hir.load ins(%src_gm : memref<16x16xf32, #hivm.address_space<gm>>) outs(%dst1_ub : memref<16x16xf32, #hivm.address_space<ub>>)
  return
}
"""


def _mk_backend_config() -> BackendConfig:
    return BackendConfig(
        accelerator="core/config/arc_config/davidV100/davidV100.yaml",
        aic_core_num=1,
        aiv_core_num=1,
        eval_config=EvalConfig(),
        optim_config=OptimConfig(optim_method=OptimType.ADAPTOR_BYPASS_OPTIM),
    )


def _pick_one(scheduled_ops, predicate, msg: str):
    matched = [sop for sop in scheduled_ops if predicate(sop)]
    assert len(matched) == 1, msg
    return matched[0]


def _build_scheduled_ops(mlir: str):
    backend_config = _mk_backend_config()
    ir = build_ir_from_hivm(mlir, param=None, backend_config=backend_config)
    backend_entity = backend_entity_build(ir, variable_ctx={})

    sub_tasks = []
    for idx, task in enumerate(backend_entity.task_dict.values()):
        task_name_lower = task.name.lower()
        if "aic" in task_name_lower:
            core_idx = 0
        elif "aiv" in task_name_lower:
            core_idx = 1
        else:
            core_idx = 0 if task.core_type == CoreType.AIC else 1
        sub_tasks.append(
            SubTaskEntity(
                root_task_name=task.name,
                index=idx,
                core_idx=core_idx,
                root_task=task,
            )
        )

    return build_predecessors(
        sub_tasks,
        backend_entity.eval_ctx,
        backend_config.eval_config.pipe_exclusive_config,
    )


def test_hivm_cross_core_sync_block_order():
    scheduled_ops = _build_scheduled_ops(MINI_HIVM_CROSS_CORE_SYNC_MLIR)

    aic_copy = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 0 and s.op.op_code == TileOpCode.COPY,
        "Expected one AIC COPY before sync_block_set",
    )
    block_set = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 0
        and s.op.op_code == TileOpCode.SET_FLAG
        and s.op.config.get("flag_id") == "block_0",
        "Expected one AIC sync_block_set (flag block_0)",
    )
    block_wait = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1
        and s.op.op_code == TileOpCode.WAIT_FLAG
        and s.op.config.get("flag_id") == "block_0",
        "Expected one AIV sync_block_wait (flag block_0)",
    )
    aiv_load = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.COPY,
        "Expected one AIV load(COPY) after sync_block_wait",
    )

    assert aic_copy in block_set.predecessors
    assert block_set in block_wait.predecessors
    assert aiv_load is not None


def test_hivm_intra_core_set_wait_order():
    scheduled_ops = _build_scheduled_ops(MINI_HIVM_INTRA_CORE_SYNC_MLIR)

    aiv_load = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.COPY,
        "Expected one AIV load(COPY) before set_flag",
    )
    local_set = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1
        and s.op.op_code == TileOpCode.SET_FLAG
        and s.op.config.get("flag_id") == "PIPE_MTE2_EVENT_ID0",
        "Expected one AIV set_flag PIPE_MTE2_EVENT_ID0",
    )
    local_wait = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1
        and s.op.op_code == TileOpCode.WAIT_FLAG
        and s.op.config.get("flag_id") == "PIPE_MTE2_EVENT_ID0",
        "Expected one AIV wait_flag PIPE_MTE2_EVENT_ID0",
    )
    aiv_vadd = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.ADD,
        "Expected one AIV vadd",
    )

    assert aiv_load in local_set.predecessors
    assert local_set in local_wait.predecessors
    assert local_wait in aiv_vadd.predecessors

    block_sync_ops = [
        s for s in scheduled_ops
        if s.op.op_code in (TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG)
        and str(s.op.config.get("flag_id", "")).startswith("block_")
    ]
    assert block_sync_ops == []


def test_hivm_pipe_barrier_on_mte2_order():
    scheduled_ops = _build_scheduled_ops(MINI_HIVM_PIPE_BARRIER_MLIR)

    loads = [s for s in scheduled_ops if s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.COPY]
    assert len(loads) == 2, "Expected two AIV load(COPY) ops"
    first_load, second_load = loads

    barrier = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.BARRIER,
        "Expected one pipe_barrier op on AIV core",
    )
    assert barrier.op.config.get("barrier_units") == [CoreUnit.AIV_MTE2]
    assert first_load in barrier.predecessors
    assert barrier in second_load.predecessors


def test_hivm_pipe_all_barrier_waits_all_aiv_units():
    scheduled_ops = _build_scheduled_ops(MINI_HIVM_PIPE_ALL_BARRIER_MLIR)

    loads = [s for s in scheduled_ops if s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.COPY]
    vadds = [s for s in scheduled_ops if s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.ADD]
    assert len(loads) == 2, "Expected two AIV load(COPY) ops"
    assert len(vadds) == 2, "Expected two AIV vadd ops"
    first_load, second_load = loads
    first_vadd, second_vadd = vadds

    barrier = _pick_one(
        scheduled_ops,
        lambda s: s.sub_task.core_idx == 1 and s.op.op_code == TileOpCode.BARRIER,
        "Expected one PIPE_ALL barrier on AIV core",
    )

    barrier_units = barrier.op.config.get("barrier_units", [])
    assert set(barrier_units) >= {CoreUnit.VEC, CoreUnit.AIV_MTE2}
    assert first_load in barrier.predecessors
    assert first_vadd in barrier.predecessors
    assert barrier in second_load.predecessors
    assert barrier in second_vadd.predecessors


def test_hivm_parser_keeps_statements_after_outer_for():
    backend_config = _mk_backend_config()
    ir = build_ir_from_hivm(MINI_HIVM_PARSE_BODY_KEEP_TAIL_MLIR, param=None, backend_config=backend_config)

    assert len(ir.ops) == 1, "Expected exactly one task"
    task = ir.ops[0]

    # Regression guard:
    # function body should keep both the outer scf.for and following top-level ops.
    assert isinstance(task.body[0], ForIR)
    tail_ops = [x for x in task.body if isinstance(x, OpIR)]
    assert [op.op_code for op in tail_ops] == [TileOpCode.BARRIER, TileOpCode.COPY]
