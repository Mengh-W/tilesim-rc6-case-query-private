# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.backend_entity.backend_logistic import SubTaskEntity, OpEntity
from core.backend.backend_entity.backend_math import EvalCtxEntity
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.pipe_tracker import PipeTracker
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.sync_tracker import SyncTracker
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.tensor_region_registry import TensorRegionRegistry
from core.common.backend_config import MutexComponents
from core.common.entity import CoreUnit, OpLevel
from core.common.tile_op_enum import TileOpCode


def _assign_ctx(sub_task: SubTaskEntity, eval_ctx: EvalCtxEntity) -> EvalCtxEntity:
    ctx = eval_ctx.create_tmp_ctx()
    for k, v in sub_task.indices.items():
        ctx.assign(k, v)
    return ctx


def _get_core_units(op: OpEntity) -> list[CoreUnit]:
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

    # Track the last ScheduledOp of each SubTask (for pre_sub_task control deps)
    subtask_last_op: dict[int, ScheduledOp] = {}

    for sub_task in sub_task_list:
        ctx = _assign_ctx(sub_task, eval_ctx)
        op_list = sub_task.expand(ctx)
        first_sop_of_subtask: ScheduledOp | None = None
        core_idx = sub_task.core_idx
        tensor_registry = tensor_registries.setdefault(core_idx, TensorRegionRegistry())

        for op in op_list:
            if op.level == OpLevel.HOST_OP:
                continue

            sop = ScheduledOp(op=op, sub_task=sub_task)
            all_scheduled_ops.append(sop)

            if first_sop_of_subtask is None:
                first_sop_of_subtask = sop

            # ===== Build predecessors =====
            predecessors: list[ScheduledOp] = []

            if op.op_code == TileOpCode.SET_FLAG:
                flag_id = op.config["flag_id"]
                src_unit = _to_core_unit(op.config.get("src_unit"))
                dst_unit = _to_core_unit(op.config.get("dst_unit"))

                # SET_FLAG 语义：src_unit 当前工作完成后发信号
                # 必须继承 src_unit pipe 上最后一个 op 的结束时间
                if src_unit is not None:
                    pipe_preds = pipe_tracker.get_predecessors([src_unit], core_idx)
                    predecessors.extend(pipe_preds)

                sync_tracker.process_set_flag(flag_id, src_unit, core_idx, sop)
                if src_unit is not None:
                    pipe_tracker.update([src_unit], core_idx, sop)

            elif op.op_code == TileOpCode.WAIT_FLAG:
                flag_id = op.config["flag_id"]
                src_unit = _to_core_unit(op.config.get("src_unit"))
                dst_unit = _to_core_unit(op.config.get("dst_unit"))

                # 1. Predecessor = corresponding SET op
                set_pred = sync_tracker.get_wait_predecessor(
                    flag_id, src_unit, core_idx, sub_task)
                if set_pred is not None:
                    predecessors.append(set_pred)

                # 2. Pipe predecessor
                if dst_unit is not None:
                    pipe_preds = pipe_tracker.get_predecessors([dst_unit], core_idx)
                    predecessors.extend(pipe_preds)

                # 3. Update pipe tracker
                if dst_unit is not None:
                    pipe_tracker.update([dst_unit], core_idx, sop)

                # 4. Cross-core block_all: stall all units of same core type
                if flag_id.startswith("block_") and dst_unit is None:
                    core_type = sub_task.root_task.core_type
                    all_units = [u for u in CoreUnit if u.core_type == core_type]
                    pipe_preds = pipe_tracker.get_predecessors(all_units, core_idx)
                    predecessors.extend(pipe_preds)
                    pipe_tracker.update(all_units, core_idx, sop)

            elif op.op_code == TileOpCode.BARRIER:
                barrier_unit = op.config.get("barrier_unit", CoreUnit.VEC)
                sync_tracker.process_barrier(barrier_unit, core_idx, sop, pipe_tracker)
                pipe_tracker.update([barrier_unit], core_idx, sop)

            else:
                # --- Regular op: collect predecessors from all sources ---
                core_units = _get_core_units(op)

                # 1. Pipe idle predecessors
                pipe_preds = pipe_tracker.get_predecessors(core_units, core_idx)
                predecessors.extend(pipe_preds)

                # 2. Barrier predecessors (one-shot pop)
                for unit in core_units:
                    barrier_pred = sync_tracker.pop_barrier_predecessor(unit, core_idx)
                    if barrier_pred is not None:
                        predecessors.append(barrier_pred)

                # 3. Tensor RAW (consumer waits for producers)
                for input_tensor in op.inputs:
                    if _is_valid_tensor(input_tensor):
                        producers = tensor_registry.find_producers(input_tensor)
                        predecessors.extend(producers)

                # 4. Tensor WAR (producer waits for consumers)
                for output_tensor in op.outputs:
                    if _is_valid_tensor(output_tensor):
                        consumers = tensor_registry.find_consumers(output_tensor)
                        predecessors.extend(consumers)

                # 5. Tensor WAW (later writer waits for earlier writer)
                for output_tensor in op.outputs:
                    if _is_valid_tensor(output_tensor):
                        prev_producers = tensor_registry.find_producers(output_tensor)
                        predecessors.extend(prev_producers)

                # --- Register current op's tensor reads/writes ---
                for output_tensor in op.outputs:
                    if _is_valid_tensor(output_tensor):
                        tensor_registry.register_producer(output_tensor, sop)

                for input_tensor in op.inputs:
                    if _is_valid_tensor(input_tensor):
                        tensor_registry.register_consumer(input_tensor, sop)

                # --- Update Pipe Tracker ---
                pipe_tracker.update(core_units, core_idx, sop)

            # Deduplicate (preserve order, use id-based dedup since ScheduledOp is not hashable)
            seen = set()
            deduped = []
            for p in predecessors:
                if id(p) not in seen:
                    seen.add(id(p))
                    deduped.append(p)
            sop.predecessors = deduped

        # Explicit pre_sub_task control dependency
        if first_sop_of_subtask is not None and sub_task.pre_sub_task is not None:
            for pre_task in sub_task.pre_sub_task:
                last_op = subtask_last_op.get(id(pre_task))
                if last_op is not None:
                    first_sop_of_subtask.predecessors.append(last_op)

        # Record last ScheduledOp of this SubTask
        if all_scheduled_ops:
            subtask_last_op[id(sub_task)] = all_scheduled_ops[-1]

    return all_scheduled_ops
