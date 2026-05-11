# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
import uuid
from typing import Tuple

from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.backend_entity.backend_logistic import SubTaskEntity, OpEntity, VFEntity
from core.backend.backend_entity.backend_math import EvalCtxEntity
from core.backend.engineering_costmodel.cache_simulator.cache_simulator import create_cache
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.build_predecessors import build_predecessors
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.pipe_tracker import CoreUnitPipeKey
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp
from core.backend.engineering_costmodel.evaluation.eng_evaluation import EngEvaluation
from core.backend.tile_op_costmodel import tile_op_dispatch
from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpEntity, TileEntity, TileOpContext
from core.backend.vf_costmodel.vf_costmodel import build_vf_info_from_entity, predict_vf_latency
from core.common.backend_config import BackendConfig, FitParamKey
from core.common.entity import CoreUnit, CoreType, MemLoc
from core.common.log_format import logging
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.config.arc_spec import load_arc_config
from core.pipeline.basic_operator import OperatorResult

logger = logging.getLogger(__name__)


def _get_core_units(op: OpEntity | VFEntity) -> list[CoreUnit]:
    if isinstance(op, VFEntity):
        return [CoreUnit.VEC]
    if op.op_code == TileOpCode.COPY:
        src_mem = op.inputs[0].mem_loc
        dst_mem = op.outputs[0].mem_loc
        return op.op_code.get_core_units(src_mem, dst_mem)
    return op.op_code.get_core_units()


class EvalByPredecessorImpl(EngEvaluation):

    def __init__(self, backend_config: BackendConfig, eval_ctx: EvalCtxEntity):
        super().__init__(backend_config, eval_ctx)
        self.mutex_config = backend_config.eval_config.pipe_exclusive_config
        self.arc_config = load_arc_config(backend_config.accelerator)
        self.l2_cache = create_cache(self.arc_config.lookup_cache_size(MemLoc.L2)[1])
        self._fit_coeff()
        self._reset_state()

    def _reset_state(self):
        self.data_transfer: dict = {}
        self.small_pkt_transfer: dict = {}
        self.l2_cache.reset()
        self.l2_hit_stat: dict[str, float] = {"hit_byte": 0, "miss_byte": 0}
        self._clear_trace()

    def _fit_coeff(self):
        self.arc_config.clock_freq *= self.eval_config.fit_param[FitParamKey.COMP_COEFF]
        self.arc_config.set_bw_coeff(self.eval_config.fit_param[FitParamKey.BW_COEFF])

    def _assign_ctx(self, sub_task: SubTaskEntity) -> EvalCtxEntity:
        ctx = self.eval_ctx.create_tmp_ctx()
        for k, v in sub_task.indices.items():
            ctx.assign(k, v)
        return ctx

    def _l2_access(self, src_tensor: TileEntity, dst_tensor: TileEntity,
                   ori_tensor: TensorEntity) -> Tuple[float, float]:
        src_mem = src_tensor.buffer_type
        dst_mem = dst_tensor.buffer_type

        if dst_mem == MemLoc.GM and src_mem in [MemLoc.L1, MemLoc.L0C, MemLoc.UB]:
            dst_tensor.buffer_type = MemLoc.L2
            data_size = math.prod(src_tensor.shape) * src_tensor.data_type_str.size
            return data_size, 0

        if src_mem == MemLoc.GM and dst_mem in [MemLoc.L1, MemLoc.UB]:
            hit_byte, miss_byte = self.l2_cache.access(ori_tensor)
            if hit_byte > 0:
                src_tensor.buffer_type = MemLoc.L2
            return hit_byte, miss_byte

        return 0.0, 0.0

    def _to_tile_op(self, op: OpEntity, core_units: list[CoreUnit]) -> TileOpEntity:
        inputs = [TileEntity.from_op_entity(inp) for inp in op.inputs]
        outputs = [TileEntity.from_op_entity(out) for out in op.outputs]
        core_num = self.backend_config.aic_core_num
        for core_unit in core_units:
            if core_unit.core_type == CoreType.AIV:
                core_num = self.backend_config.aiv_core_num
                break

        if op.op_code == TileOpCode.COPY:
            hit, miss = self._l2_access(inputs[0], outputs[0], op.inputs[0])
            self.l2_hit_stat["hit_byte"] += hit
            self.l2_hit_stat["miss_byte"] += miss
            data_transfer_describe = MemLoc.path_name(op.inputs[0].mem_loc, op.outputs[0].mem_loc)
            self.data_transfer[data_transfer_describe] = self.data_transfer.setdefault(
                data_transfer_describe, 0) + math.prod(inputs[0].shape) * inputs[0].data_type_str.size

        context = TileOpContext(
            arc_config=self.arc_config,
            core_num=core_num,
            barrier=False,
            enable_small_pkt_bw=True
        )

        return TileOpEntity(
            magic=uuid.uuid4().int,
            i_operand=inputs,
            o_operand=outputs,
            context=context,
            opcode=op.op_code
        )

    # ------------------------------------------------------------------
    # Phase 2: schedule & evaluate
    # ------------------------------------------------------------------

    def _schedule_and_evaluate(self, all_sops: list[ScheduledOp]) -> OperatorResult:
        """DAG scheduling + timing + result aggregation."""
        max_latency = 0.0
        max_latency_core = 0
        component_working: dict[CoreUnitPipeKey, float] = {}

        sync_op_codes = (TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG, TileOpCode.BARRIER)
        for sop in all_sops:
            op = sop.op
            core_idx = sop.sub_task.core_idx

            if isinstance(op, OpEntity) and op.op_code in sync_op_codes:
                pred_end = max((p.end_time for p in sop.predecessors), default=0.0)
                sop.start_time = pred_end
                sop.end_time = pred_end
                sop.duration = 0.0
                continue

            # 1. Max predecessor end time
            pred_end_time = max((p.end_time for p in sop.predecessors), default=0.0)

            # 2. Compute duration via costmodel
            core_units = _get_core_units(op)
            if isinstance(op, VFEntity):
                vf_info = build_vf_info_from_entity(
                    op,
                    TileOpContext(
                        arc_config=self.arc_config,
                        core_num=self.backend_config.aiv_core_num,
                        barrier=False,
                        enable_small_pkt_bw=True,
                    ),
                )
                latency = predict_vf_latency(vf_info)
            else:
                tile_op = self._to_tile_op(op, core_units)
                latency = tile_op_dispatch(tile_op=tile_op, op_type=TileOpType.PLAIN)

            # 3. Schedule
            sop.start_time = pred_end_time
            sop.duration = latency.latency
            sop.end_time = pred_end_time + latency.latency
            sop.core_units = core_units

            # 4. Aggregate statistics
            core_idx = sop.sub_task.core_idx
            for unit in core_units:
                key = CoreUnitPipeKey(unit, core_idx)
                component_working[key] = component_working.get(key, 0) + latency.latency

            if sop.end_time > max_latency:
                max_latency = sop.end_time
                max_latency_core = core_idx

            # Small packet transfer aggregation
            for path, data_size in latency.small_pkt_transfer.items():
                self.small_pkt_transfer[path] = self.small_pkt_transfer.get(path, 0) + data_size

            # Trace
            self._add_trace(op, sop.start_time, sop.duration, core_units, core_idx)

            # Update task end time
            sop.sub_task.task_end_time = max(sop.sub_task.task_end_time, sop.end_time)

        # Build result
        result = OperatorResult()
        result.latency = max_latency

        def _working(unit: CoreUnit, core_idx: int) -> float:
            return component_working.get(CoreUnitPipeKey(unit, core_idx), 0)

        result.aic_cube_time = _working(CoreUnit.CUBE, max_latency_core)
        result.aic_mte2_time = _working(CoreUnit.AIC_MTE2, max_latency_core)
        result.aic_mte1_time = _working(CoreUnit.AIC_MTE1, max_latency_core)
        result.aic_fixpipe_time = _working(CoreUnit.AIC_FIXPIPE, max_latency_core)
        result.aiv_vec_time = _working(CoreUnit.VEC, max_latency_core)
        result.aiv_mte2_time = _working(CoreUnit.AIV_MTE2, max_latency_core)
        result.aiv_mte3_time = _working(CoreUnit.AIV_MTE3, max_latency_core)

        result.trace = self._get_trace()
        result.data_transfer = self.data_transfer
        result.small_pkt_transfer = self.small_pkt_transfer

        l2_hit = self.l2_hit_stat.get("hit_byte", 0)
        l2_miss = self.l2_hit_stat.get("miss_byte", 0)
        result.l2_access_rate = l2_hit / (l2_hit + l2_miss) if (l2_hit + l2_miss) > 0 else 0

        return result

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def _snapshot_block_flags(self, all_sops: list[ScheduledOp]) -> dict:
        """Build convergence snapshot of cross-core block_ flag end times."""
        snapshot: dict = {}
        for sop in all_sops:
            if isinstance(sop.op, OpEntity) and sop.op.op_code == TileOpCode.SET_FLAG:
                flag_id = sop.op.config.get("flag_id", "")
                if flag_id.startswith("block_"):
                    src_unit = sop.op.config.get("src_unit")
                    key = (flag_id, CoreUnitPipeKey(src_unit, sop.sub_task.core_idx))
                    snapshot[key] = sop.end_time
        return snapshot

    def eval(self, sub_task_list: list[SubTaskEntity]) -> OperatorResult:
        for sub_task in sub_task_list:
            sub_task.task_end_time = 0.0

        prev_snapshot: dict = {}
        loop_count = 0
        max_loops = 10

        while True:
            all_sops = build_predecessors(
                sub_task_list, self.eval_ctx, self.mutex_config)
            self._reset_state()
            result = self._schedule_and_evaluate(all_sops)

            current_snapshot = self._snapshot_block_flags(all_sops)
            if self._is_converged(current_snapshot, prev_snapshot):
                break
            if loop_count >= max_loops:
                logger.warning("cross-core sync not converged after %d rounds", max_loops)
                break

            prev_snapshot = current_snapshot
            for sub_task in sub_task_list:
                sub_task.task_end_time = 0.0
            loop_count += 1

        result.aic_cycles = round(result.aic_cube_time * self.arc_config.clock_freq)
        result.aiv_cycles = round(result.aiv_vec_time * self.arc_config.clock_freq)
        return result

    @staticmethod
    def _is_converged(current: dict, prev: dict, tolerance: float = 1e-6) -> bool:
        if set(current.keys()) != set(prev.keys()):
            return False
        return all(abs(current[k] - prev[k]) < tolerance for k in current)
