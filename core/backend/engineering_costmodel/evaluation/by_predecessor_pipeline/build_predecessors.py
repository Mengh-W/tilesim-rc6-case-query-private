# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.backend_entity.backend_logistic import SubTaskEntity, OpEntity, VFEntity, LogisticEntity
from core.backend.backend_entity.backend_math import EvalCtxEntity
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.pipe_tracker import PipeTracker
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.sync_tracker import SyncTracker
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.tensor_region_registry import \
    TensorRegionRegistry
from core.common.backend_config import MutexComponents
from core.common.entity import CoreUnit, OpLevel
from core.common.tile_op_enum import TileOpCode


def _assign_ctx(sub_task: SubTaskEntity, eval_ctx: EvalCtxEntity) -> EvalCtxEntity:
    ctx = eval_ctx.create_tmp_ctx()
    for k, v in sub_task.indices.items():
        ctx.assign(k, v)
    return ctx


def _get_core_units(op: OpEntity | VFEntity) -> list[CoreUnit]:
    if isinstance(op, VFEntity):
        return [CoreUnit.VEC]
    if op.op_code == TileOpCode.COPY:
        src_mem = op.inputs[0].mem_loc
        dst_mem = op.outputs[0].mem_loc
        return op.op_code.get_core_units(src_mem, dst_mem)
    return op.op_code.get_core_units()


def _to_core_unit(value) -> CoreUnit | None:
    """Convert a CoreUnit enum or string representation to CoreUnit enum."""
    if value is None:
        return None
    if isinstance(value, CoreUnit):
        return value
    if isinstance(value, str):
        # Handle 'CoreUnit.AIC_FIXPIPE' or 'AIC_FIXPIPE'
        name = value.split('.')[-1]
        return CoreUnit[name]
    return None


def _is_valid_tensor(t) -> bool:
    """Check if an object is a TensorEntity with region info for tracking."""
    return (isinstance(t, TensorEntity)
            and (t.raw_name is not None or t.name is not None)
            and t.offset is not None)


def _build_preds_for_set_flag(op: OpEntity, sop: ScheduledOp, core_idx: int,
                              pipe_tracker: PipeTracker,
                              sync_tracker: SyncTracker) -> list[ScheduledOp]:
    predecessors: list[ScheduledOp] = []
    flag_id = op.config["flag_id"]
    src_unit = _to_core_unit(op.config.get("src_unit"))
    if src_unit is not None:
        predecessors.extend(pipe_tracker.get_predecessors([src_unit], core_idx))
    sync_tracker.process_set_flag(flag_id, src_unit, core_idx, sop)
    if src_unit is not None:
        pipe_tracker.update([src_unit], core_idx, sop)
    return predecessors


def _build_preds_for_wait_flag(op: OpEntity, sop: ScheduledOp, core_idx: int,
                               sub_task: SubTaskEntity, pipe_tracker: PipeTracker,
                               sync_tracker: SyncTracker) -> list[ScheduledOp]:
    predecessors: list[ScheduledOp] = []
    flag_id = op.config["flag_id"]
    src_unit = _to_core_unit(op.config.get("src_unit"))
    dst_unit = _to_core_unit(op.config.get("dst_unit"))

    set_pred = sync_tracker.get_wait_predecessor(flag_id, src_unit, core_idx, sub_task)
    if set_pred is not None:
        predecessors.append(set_pred)

    if dst_unit is not None:
        predecessors.extend(pipe_tracker.get_predecessors([dst_unit], core_idx))
        pipe_tracker.update([dst_unit], core_idx, sop)

    if flag_id.startswith("block_") and dst_unit is None:
        core_type = sub_task.root_task.core_type
        all_units = [u for u in CoreUnit if u.core_type == core_type]
        predecessors.extend(pipe_tracker.get_predecessors(all_units, core_idx))
        pipe_tracker.update(all_units, core_idx, sop)

    return predecessors


def _build_preds_for_barrier(op: OpEntity, sop: ScheduledOp, core_idx: int,
                             pipe_tracker: PipeTracker,
                             sync_tracker: SyncTracker) -> list[ScheduledOp]:
    predecessors = []
    barrier_units = op.config.get("barrier_units")
    if not barrier_units:
        # backward compatibility for legacy single-unit barrier config
        legacy_unit = _to_core_unit(op.config.get("barrier_unit"))
        barrier_units = [legacy_unit] if legacy_unit is not None else []

    for barrier_unit in barrier_units:
        sync_tracker.process_barrier(barrier_unit, core_idx, sop, pipe_tracker)
    # Query every resource before publishing this multi-resource barrier;
    # otherwise a later mutex query can read the barrier itself.
    pipe_tracker.update(barrier_units, core_idx, sop)
    # process_barrier writes predecessors onto sop directly.
    predecessors.extend(sop.predecessors)
    return predecessors


def _build_preds_for_regular(op: OpEntity | VFEntity, sop: ScheduledOp, core_idx: int,
                             pipe_tracker: PipeTracker, sync_tracker: SyncTracker,
                             tensor_registry: TensorRegionRegistry) -> list[ScheduledOp]:
    predecessors: list[ScheduledOp] = []
    core_units = _get_core_units(op)
    predecessors.extend(pipe_tracker.get_predecessors(core_units, core_idx))

    for unit in core_units:
        barrier_pred = sync_tracker.pop_barrier_predecessor(unit, core_idx)
        if barrier_pred is not None:
            predecessors.append(barrier_pred)

    for input_tensor in op.inputs:
        if _is_valid_tensor(input_tensor):
            predecessors.extend(tensor_registry.find_producers(input_tensor))

    for output_tensor in op.outputs:
        if _is_valid_tensor(output_tensor):
            predecessors.extend(tensor_registry.find_consumers(output_tensor))
            predecessors.extend(tensor_registry.find_producers(output_tensor))

    for output_tensor in op.outputs:
        if _is_valid_tensor(output_tensor):
            tensor_registry.register_producer(output_tensor, sop)

    for input_tensor in op.inputs:
        if _is_valid_tensor(input_tensor):
            tensor_registry.register_consumer(input_tensor, sop)

    pipe_tracker.update(core_units, core_idx, sop)
    return predecessors


def _dedup_predecessors(predecessors: list[ScheduledOp]) -> list[ScheduledOp]:
    seen: set[int] = set()
    deduped: list[ScheduledOp] = []
    for p in predecessors:
        if id(p) not in seen:
            seen.add(id(p))
            deduped.append(p)
    return deduped


def build_predecessors(sub_task_list: list[SubTaskEntity],
                       eval_ctx: EvalCtxEntity,
                       mutex_config: MutexComponents) -> list[ScheduledOp]:
    """Phase 1: iterate all SubTasks, expand ops, build predecessor graph."""
    # Per-core tensor registries prevent false cross-core dependencies for
    # local buffers (UB/L1/L0). Cross-core sync is handled by set/wait flags.
    tensor_registries: dict[int, TensorRegionRegistry] = {}
    pipe_tracker = PipeTracker(mutex_config)
    sync_tracker = SyncTracker()
    all_scheduled_ops: list[ScheduledOp] = []

    for sub_task in sub_task_list:
        ctx = _assign_ctx(sub_task, eval_ctx)
        op_list: list[LogisticEntity] = sub_task.expand(ctx)
        core_idx = sub_task.core_idx
        tensor_registry = tensor_registries.setdefault(core_idx, TensorRegionRegistry())

        for op in op_list:
            if isinstance(op, OpEntity) and op.level == OpLevel.HOST_OP:
                continue

            sop = ScheduledOp(op=op, sub_task=sub_task)
            all_scheduled_ops.append(sop)

            if isinstance(op, OpEntity) and op.op_code == TileOpCode.SET_FLAG:
                preds = _build_preds_for_set_flag(op, sop, core_idx, pipe_tracker, sync_tracker)
            elif isinstance(op, OpEntity) and op.op_code == TileOpCode.WAIT_FLAG:
                preds = _build_preds_for_wait_flag(op, sop, core_idx, sub_task, pipe_tracker, sync_tracker)
            elif isinstance(op, OpEntity) and op.op_code == TileOpCode.BARRIER:
                preds = _build_preds_for_barrier(op, sop, core_idx, pipe_tracker, sync_tracker)
            else:
                preds = _build_preds_for_regular(op, sop, core_idx, pipe_tracker, sync_tracker, tensor_registry)

            sop.predecessors = _dedup_predecessors(preds)

    return all_scheduled_ops
