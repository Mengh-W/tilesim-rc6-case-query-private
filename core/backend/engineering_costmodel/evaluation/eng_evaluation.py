# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod
from copy import copy

from core.backend.backend_entity.backend_logistic import SubTaskEntity, OpEntity, VFEntity
from core.backend.backend_entity.backend_math import EvalCtxEntity
from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.common.backend_config import BackendConfig
from core.pipeline.basic_operator import OperatorResult


class EngEvaluation(ABC):

    def __init__(self, backend_config: BackendConfig, eval_ctx: EvalCtxEntity):
        self.backend_config = copy(backend_config)
        self.eval_ctx = copy(eval_ctx)
        self.eval_config = self.backend_config.eval_config
        self.trace = []
        self.event_cnt = 0

    # Thread display order within each Core pid (lower = higher in viewer)
    _THREAD_SORT_INDEX = {
        'aic_mte2': 0,
        'aic_mte1': 1,
        'cube': 2,
        'aic_fixpipe': 3,
        'aiv_mte2': 4,
        'vec': 5,
        'aiv_mte3': 6,
        'aic_mte3': 7,
    }

    def _get_trace(self):
        return {"traceEvents": self.trace}

    def _clear_trace(self):
        """清空trace记录"""
        self.trace = []
        self.event_cnt = 0
        self._trace_pids: set = set()  # track which pids+tids already have metadata

    def _add_trace(self, op: OpEntity | VFEntity, start_time: float, duration: float,
                   core_units: list[CoreUnit], core_idx=0):
        """记录trace — AIC 和 AIV 同核共享同一 pid，按 tid 区分"""
        if duration == 0:
            return
        event = "VF_SEG" if isinstance(op, VFEntity) else op.op_code.value
        if isinstance(op, OpEntity) and op.op_code == TileOpCode.COPY:
            event = f"copy_{op.inputs[0].mem_loc.name}→{op.outputs[0].mem_loc.name}"
        pid = f'Core_{core_idx}'
        self._ensure_process_meta(pid, core_idx)
        for unit in core_units:
            self._ensure_thread_meta(pid, unit.name)
            self._emit_trace_event(op, event, start_time, duration, pid, unit.name, core_idx)

    def _ensure_process_meta(self, pid: str, core_idx: int):
        if not hasattr(self, '_trace_pids'):
            self._trace_pids = set()
        if pid in self._trace_pids:
            return
        self._trace_pids.add(pid)
        self.trace.append({
            'name': 'process_name', 'ph': 'M',
            'pid': pid, 'tid': '',
            'args': {'name': f'Core {core_idx}'},
        })
        self.trace.append({
            'name': 'process_sort_index', 'ph': 'M',
            'pid': pid, 'tid': '',
            'args': {'sort_index': core_idx},
        })

    def _ensure_thread_meta(self, pid: str, tid: str):
        meta_key = (pid, tid)
        if meta_key in self._trace_pids:
            return
        self._trace_pids.add(meta_key)
        sort_idx = self._THREAD_SORT_INDEX.get(tid.lower(), 99)
        self.trace.append({
            'name': 'thread_name', 'ph': 'M',
            'pid': pid, 'tid': tid,
            'args': {'name': tid.upper()},
        })
        self.trace.append({
            'name': 'thread_sort_index', 'ph': 'M',
            'pid': pid, 'tid': tid,
            'args': {'sort_index': sort_idx},
        })

    def _emit_trace_event(self, op: OpEntity | VFEntity, event: str, start_time: float,
                          duration: float, pid: str, tid: str, core_idx: int):
        op_name = "VF_SEG" if isinstance(op, VFEntity) else op.op_code.value
        self.trace.append({
            'name': event,
            'cat': f"{op.op_id}_{self.event_cnt}",
            'ph': 'X',
            'ts': start_time,
            'dur': duration,
            'pid': pid,
            'tid': tid,
            'args': {
                'op': op_name,
                'core': core_idx,
                'shape_in': str([list(t.shape) for t in op.inputs if hasattr(t, 'shape')]),
                'shape_out': str([list(t.shape) for t in op.outputs if hasattr(t, 'shape')]),
            },
        })
        self.event_cnt += 1

    @abstractmethod
    def eval(self, sub_task_list: list[SubTaskEntity]) -> OperatorResult:
        pass
