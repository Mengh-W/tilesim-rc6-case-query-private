# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from core.arch.performance import BandwidthRequest
from core.backend.theoretical_costmodel.logical_graph.graph import LogicalOp, LogicalOpGraph, LogicalTensor
from core.backend.tile_op_costmodel import tile_op_dispatch
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.common.backend_config import ResolvedBackend, FitParamKey
from core.common.entity import CoreType, CoreUnit, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.pipeline.basic_operator import OperatorResult


@dataclass
class CoreUnitPipe:
    pipe_manager: dict[CoreUnit, float] = field(default_factory=dict)

    def get_pipe(self, comp: CoreUnit) -> float:
        return self.pipe_manager.get(comp, 0.0)

    def update_pipe(self, comp: CoreUnit, duration: float):
        self.pipe_manager[comp] = self.pipe_manager.get(comp, 0.0) + duration


@dataclass
class CacheStorage:
    cache_manager: dict[MemLoc, set[str]] = field(default_factory=dict)
    tensor_recent_store: dict[str, MemLoc] = field(default_factory=dict)

    def mov_in(self, tensors: TileEntity | list[TileEntity], mem_loc: MemLoc):
        tensor_list = tensors if isinstance(tensors, list) else [tensors]
        cache_set = self.cache_manager.get(mem_loc, set())
        for tensor in tensor_list:
            cache_set.add(str(tensor.magic))
            self.tensor_recent_store[str(tensor.magic)] = mem_loc
        self.cache_manager[mem_loc] = cache_set

    def in_cache(self, tensor: TileEntity, mem_loc: MemLoc) -> bool:
        return str(tensor.magic) in self.cache_manager.get(mem_loc, set())

    def get_store_cache(self, tensor: TileEntity) -> MemLoc:
        return self.tensor_recent_store.get(str(tensor.magic), tensor.buffer_type)


def aggregate_aiv_time(
    vec_time: float,
    mte2_time: float,
    mte3_time: float,
    *,
    mte23_parallel: bool = False,
) -> float:
    """Combine AIV component times under the selected MTE overlap policy."""
    mte_time = max(mte2_time, mte3_time) if mte23_parallel else mte2_time + mte3_time
    return max(vec_time, mte_time)


class TheoreticalRooflineEval:
    def __init__(self, backend: ResolvedBackend):
        self.backend = backend
        self.eval_config = backend.eval_config
        self.arc_config = backend.hardware.config
        self._fit_coeff()

        self.data_transfer: dict[str, float] = {}
        self.core_unit_pipe = CoreUnitPipe()
        self.cache_storage = CacheStorage()
        self.store_tensor: set[str] = set()
        self.whitebox_costmodel: list[dict[str, Any]] = []

        self.aiv_core = self.arc_config.core_config.vec_core_num
        self.aic_core = self.arc_config.core_config.cube_core_num
        if backend.aiv_core_num is not None and backend.aiv_core_num > 0:
            self.aiv_core = backend.aiv_core_num
        if backend.aic_core_num is not None and backend.aic_core_num > 0:
            self.aic_core = backend.aic_core_num

        self.ub_2_l2 = self._bandwidth_per_core(MemLoc.UB, MemLoc.L2, CoreType.AIV, self.aiv_core)
        self.l2_2_ub = self._bandwidth_per_core(MemLoc.L2, MemLoc.UB, CoreType.AIV, self.aiv_core)
        self.gm_2_ub = self._bandwidth_per_core(MemLoc.GM, MemLoc.UB, CoreType.AIV, self.aiv_core)
        self.l0c_2_l2 = self._bandwidth_per_core(MemLoc.L0C, MemLoc.L2, CoreType.AIC, self.aic_core)

    def _bandwidth_per_core(self, src_mem, dst_mem, core_type, core_count):
        prediction = self.arc_config.performance.predict_bandwidth(
            BandwidthRequest(1, 1024 * 1024, src_mem, dst_mem, core_type, core_count)
        )
        return prediction.bandwidth / core_count

    def _fit_coeff(self):
        comp_coeff = self.eval_config.fit_param.get(FitParamKey.COMP_COEFF, 1.0) or 1.0
        bw_coeff = self.eval_config.fit_param.get(FitParamKey.BW_COEFF, 1.0) or 1.0
        self.arc_config.set_comp_coeff(comp_coeff)
        self.arc_config.set_bw_coeff(bw_coeff)

    def eval(self, graph: LogicalOpGraph) -> OperatorResult:
        self._find_store_tensor(graph)
        for op in graph.ops:
            self._process_op(op)

        aic_time = max(
            self.core_unit_pipe.get_pipe(CoreUnit.CUBE),
            self.core_unit_pipe.get_pipe(CoreUnit.AIC_MTE2),
            self.core_unit_pipe.get_pipe(CoreUnit.AIC_FIXPIPE),
        )
        aiv_time = aggregate_aiv_time(
            self.core_unit_pipe.get_pipe(CoreUnit.VEC),
            self.core_unit_pipe.get_pipe(CoreUnit.AIV_MTE2),
            self.core_unit_pipe.get_pipe(CoreUnit.AIV_MTE3),
            mte23_parallel=self.eval_config.aiv_mte23_parallel,
        )
        result = OperatorResult(
            latency=max(aic_time, aiv_time),
            aic_time=aic_time,
            aic_cube_time=self.core_unit_pipe.get_pipe(CoreUnit.CUBE),
            aic_mte2_time=self.core_unit_pipe.get_pipe(CoreUnit.AIC_MTE2),
            aic_fixpipe_time=self.core_unit_pipe.get_pipe(CoreUnit.AIC_FIXPIPE),
            aiv_time=aiv_time,
            aiv_vec_time=self.core_unit_pipe.get_pipe(CoreUnit.VEC),
            aiv_mte2_time=self.core_unit_pipe.get_pipe(CoreUnit.AIV_MTE2),
            aiv_mte3_time=self.core_unit_pipe.get_pipe(CoreUnit.AIV_MTE3),
            data_transfer=self.data_transfer,
        )
        result.tuning_result["whitebox_costmodel"] = self.whitebox_costmodel
        return result

    def _process_op(self, op: LogicalOp):
        if op.op_code in {TileOpCode.SCALAR_AIV, TileOpCode.SCALAR_AIC}:
            return
        if op.op_code in {TileOpCode.COPY, TileOpCode.STORE, TileOpCode.LOAD}:
            self._process_copy_marker(op)
            return
        tile_op = self._convert_to_tile_op(op)
        cost_record = None
        if op.op_code == TileOpCode.SPARSE_CUBE_LOAD:
            self._process_sparse_cube_load(tile_op)
            return
        if op.op_code in {TileOpCode.GEMM, TileOpCode.MMAD}:
            cost_record = self._process_gemm(tile_op)
        else:
            cost_record = self._process_vec_op(tile_op)
        for tensor in tile_op.o_operand:
            if str(tensor.magic) in self.store_tensor:
                memory_records = cost_record.get("memory_access") if cost_record is not None else None
                self._process_copy_out(tensor, memory_records=memory_records)

    def _convert_to_tile_op(self, op: LogicalOp) -> TileOpEntity:
        opcode = TileOpCode.GEMM if op.op_code == TileOpCode.MMAD else op.op_code
        attrs = dict(op.attrs or {})
        if opcode == TileOpCode.GEMM:
            attrs["_enable_gemm_ga"] = self.eval_config.enable_gemm_ga
            attrs["_gemm_default_tiling"] = self.eval_config.gemm_default_tiling
        context = TileOpContext(
            arc_config=self.arc_config,
            core_num=self.aic_core if self._op_core_type(op) == CoreType.AIC else self.aiv_core,
            barrier=False,
            enable_small_pkt_bw=False,
        )
        return TileOpEntity(
            magic=op.name,
            opcode=opcode,
            i_operand=[self._tile(tensor) for tensor in op.inputs],
            o_operand=[self._tile(tensor) for tensor in op.outputs],
            context=context,
            attrs=attrs,
        )

    def _tile(self, tensor: LogicalTensor) -> TileEntity:
        return TileEntity(
            magic=tensor.name,
            data_type_str=tensor.dtype,
            buffer_type=tensor.mem_loc,
            shape=list(tensor.shape),
            offset=list(tensor.offset or []),
            raw_magic=tensor.raw_name,
            raw_shape=list(tensor.raw_shape or tensor.shape),
        )

    def _calc_copy_time(
        self,
        tensor: TileEntity,
        src_mem: MemLoc,
        dst_mem: MemLoc,
        *,
        memory_records: list[dict[str, Any]] | None = None,
        reason: str = "copy",
    ) -> float:
        if self.cache_storage.in_cache(tensor, dst_mem):
            return 0.0
        if src_mem == MemLoc.GM and dst_mem == MemLoc.UB:
            bw = self.gm_2_ub
            core_num = self.aiv_core
        elif src_mem == MemLoc.L2 and dst_mem == MemLoc.UB:
            bw = self.l2_2_ub
            core_num = self.aiv_core
        elif src_mem == MemLoc.UB and dst_mem == MemLoc.L2:
            bw = self.ub_2_l2
            core_num = self.aiv_core
        elif src_mem == MemLoc.L0C and dst_mem == MemLoc.L2:
            bw = self.l0c_2_l2
            core_num = self.aic_core
        else:
            raise NotImplementedError(f"{src_mem} -> {dst_mem} copy time not implemented in theoretical roofline")

        data_size = math.prod(tensor.shape) * tensor.data_type_str.size
        copy_time = data_size / bw / core_num
        self.cache_storage.mov_in(tensor, dst_mem)
        self._add_data_transfer(src_mem, dst_mem, data_size)
        if memory_records is not None:
            memory_records.append(self._memory_record(tensor, src_mem, dst_mem, data_size, copy_time, reason=reason))
        return copy_time

    def _process_copy_marker(self, op: LogicalOp):
        if not op.inputs or not op.outputs:
            return
        src = self._tile(op.inputs[0])
        dst = self._tile(op.outputs[0])
        if op.outputs[0].is_func_arg:
            self._process_copy_out(src)
            return
        if op.op_code == TileOpCode.STORE:
            # STORE = 最终输出写回标记。写回已在产出算子处理完后通过
            # store_tensor 触发（纯 AIV 收尾 UB->L2/MTE3；AIC 收尾
            # L0C->L2/FIXPIPE），这里只做兜底：已写回（L2）或已在集合中
            # 则跳过，不再产生假 UB->UB COPY 的 VEC 成本，也不重复写回。
            if str(src.magic) in self.store_tensor:
                return
            store_cache = self.cache_storage.get_store_cache(src)
            if store_cache == MemLoc.L2:
                return
            if store_cache == MemLoc.UB:
                self._process_copy_out(src)
            return
        else:
            src_cache = self.cache_storage.get_store_cache(src)
            dst_cache = self.cache_storage.get_store_cache(dst)
            if src_cache == MemLoc.UB and dst_cache == MemLoc.UB:
                copy_op = TileOpEntity(
                    magic=op.name,
                    opcode=TileOpCode.COPY,
                    i_operand=[TileEntity(
                        magic=src.magic,
                        data_type_str=src.data_type_str,
                        buffer_type=src_cache,
                        shape=src.shape,
                        offset=src.offset,
                        raw_magic=src.raw_magic,
                        raw_shape=src.raw_shape,
                    )],
                    o_operand=[TileEntity(
                        magic=dst.magic,
                        data_type_str=dst.data_type_str,
                        buffer_type=dst_cache,
                        shape=dst.shape,
                        offset=dst.offset,
                        raw_magic=dst.raw_magic,
                        raw_shape=dst.raw_shape,
                    )],
                    context=TileOpContext(
                        arc_config=self.arc_config,
                        core_num=self.aiv_core,
                        barrier=False,
                        enable_small_pkt_bw=False,
                    ),
                )
                duration = tile_op_dispatch(copy_op, TileOpType.PLAIN)
                self.core_unit_pipe.update_pipe(CoreUnit.VEC, duration.latency / self.aiv_core)
            else:
                # COPY 中间搬移：目标为 UB 计 MTE2 读入（GM/L2 -> UB），
                # 目标为 GM 计 MTE3 写回（UB -> L2）；路径不支持时仅更新缓存标记保底。
                dst_target = dst.buffer_type
                price_mem = MemLoc.UB if dst_target == MemLoc.UB else MemLoc.L2
                unit = CoreUnit.AIV_MTE2 if dst_target == MemLoc.UB else CoreUnit.AIV_MTE3
                if src_cache != price_mem:
                    try:
                        copy_time = self._calc_copy_time(src, src_cache, price_mem)
                        self.core_unit_pipe.update_pipe(unit, copy_time)
                    except NotImplementedError:
                        pass
                self.cache_storage.mov_in(dst, price_mem)
                dst.buffer_type = price_mem

    def _process_copy_out(self, tensor: TileEntity, *, memory_records: list[dict[str, Any]] | None = None):
        store_cache = self.cache_storage.get_store_cache(tensor)
        if store_cache == MemLoc.L2:
            return
        copy_out_time = self._calc_copy_time(
            tensor,
            store_cache,
            MemLoc.L2,
            memory_records=memory_records,
            reason="copy_out",
        )
        if store_cache == MemLoc.UB:
            core_unit = CoreUnit.AIV_MTE3
        elif store_cache == MemLoc.L0C:
            core_unit = CoreUnit.AIC_FIXPIPE
        else:
            raise NotImplementedError(f"copy out from {store_cache} not implemented in theoretical roofline")
        self.core_unit_pipe.update_pipe(core_unit, copy_out_time)

    def _process_gemm(self, op: TileOpEntity) -> dict[str, Any]:
        for tensor in op.i_operand:
            if self.cache_storage.in_cache(tensor, MemLoc.L2):
                tensor.buffer_type = MemLoc.L2
        op_duration = tile_op_dispatch(op, TileOpType.PLAIN, version=-1)
        cost_record = self._record_whitebox_cost(op, op_duration, version=-1)
        self.core_unit_pipe.update_pipe(CoreUnit.CUBE, op_duration.unit_latency[CoreUnit.CUBE])
        self.core_unit_pipe.update_pipe(CoreUnit.AIC_MTE2, op_duration.unit_latency[CoreUnit.AIC_MTE2])
        for path, data_size in op_duration.data_transfer.items():
            self._add_data_transfer(path[0], path[1], data_size)
        self.cache_storage.mov_in(op.i_operand, MemLoc.L2)
        self.cache_storage.mov_in(op.o_operand, MemLoc.L0C)
        return cost_record

    def _process_sparse_cube_load(self, op: TileOpEntity):
        """Model sparse K/V cube-side load into L1 on AIC MTE2.

        移植自 master optimal_pipeline_theo_model._process_sparse_cube_load：
        data_size = dst 元素量 × access_groups × distinct_ratio，按 GM->L1
        （或 GM->L2 + L2->L1 两段取瓶颈）在 AIC_MTE2 计费。
        """
        if len(op.i_operand) != 1 or len(op.o_operand) != 1:
            raise ValueError("sparse_cube_load should have one input and one output")

        src_tensor = op.i_operand[0]
        dst_tensor = op.o_operand[0]

        src_mem = src_tensor.buffer_type
        dst_mem = dst_tensor.buffer_type
        if dst_mem != MemLoc.L1:
            raise ValueError("sparse_cube_load dst should be in L1")

        attrs = op.attrs or {}
        access_groups = int(attrs.get("access_groups", 1) or 1)
        distinct_ratio = float(attrs.get("distinct_ratio", 1.0) or 1.0)

        data_size = math.prod(dst_tensor.shape) * dst_tensor.data_type_str.size
        data_size *= access_groups * distinct_ratio

        if data_size <= 0:
            self.cache_storage.mov_in(dst_tensor, MemLoc.L1)
            return

        if src_mem == MemLoc.GM and dst_mem == MemLoc.L1:
            # dev_zzh 带宽模型为 GM->L1 直接路径（无 GM->L2 曲线），单段计费
            copy_time = data_size / self._bandwidth_total(MemLoc.GM, MemLoc.L1)
            self._add_data_transfer(MemLoc.GM, MemLoc.L1, data_size)
        else:
            raise NotImplementedError(f"{src_mem} -> {dst_mem} sparse cube load not implemented")

        self.core_unit_pipe.update_pipe(CoreUnit.AIC_MTE2, copy_time)
        self.cache_storage.mov_in(dst_tensor, MemLoc.L1)

    def _bandwidth_total(self, src_mem: MemLoc, dst_mem: MemLoc) -> float:
        per_core = self.arc_config.performance.predict_bandwidth(
            BandwidthRequest(1, 1024 * 1024, src_mem, dst_mem, CoreType.AIC, self.aic_core)
        ).bandwidth
        return per_core

    def _process_vec_op(self, op: TileOpEntity) -> dict[str, Any]:
        copy_in_time = 0.0
        memory_records: list[dict[str, Any]] = []
        for tensor in op.i_operand:
            if self.cache_storage.in_cache(tensor, MemLoc.UB):
                continue
            if self.cache_storage.in_cache(tensor, MemLoc.L2):
                copy_in_time += self._calc_copy_time(
                    tensor,
                    MemLoc.L2,
                    MemLoc.UB,
                    memory_records=memory_records,
                    reason="copy_in",
                )
            else:
                copy_in_time += self._calc_copy_time(
                    tensor,
                    MemLoc.GM,
                    MemLoc.UB,
                    memory_records=memory_records,
                    reason="copy_in",
                )
        self.core_unit_pipe.update_pipe(CoreUnit.AIV_MTE2, copy_in_time)

        op_duration = tile_op_dispatch(op, TileOpType.PLAIN)
        cost_record = self._record_whitebox_cost(op, op_duration, memory_records=memory_records)
        self.core_unit_pipe.update_pipe(CoreUnit.VEC, op_duration.latency / self.aiv_core)
        self.cache_storage.mov_in(op.o_operand, MemLoc.UB)
        return cost_record

    def _find_store_tensor(self, graph: LogicalOpGraph):
        producer_core: dict[str, CoreType] = {}
        consumer_core: dict[str, set[CoreType]] = {}
        for op in graph.ops:
            if op.op_code == TileOpCode.COPY:
                if op.inputs and op.outputs and op.outputs[0].is_func_arg:
                    self.store_tensor.add(op.inputs[0].name)
                continue
            if op.op_code == TileOpCode.STORE:
                # torch 适配器路径的最终输出写回标记：只有被 STORE 标记的
                # 最终输出需要写回；中间 AIV 张量不会进入该集合，避免逐算子
                # 向外搬运导致 MTE3 激增。
                if op.inputs:
                    self.store_tensor.add(op.inputs[0].name)
                continue
            core_type = self._op_core_type(op)
            for tensor in op.inputs:
                consumer_core.setdefault(tensor.name, set()).add(core_type)
            for tensor in op.outputs:
                producer_core[tensor.name] = core_type
        for tensor_name, producer in producer_core.items():
            consumers = consumer_core.get(tensor_name, set())
            if any(consumer != producer for consumer in consumers):
                self.store_tensor.add(tensor_name)

    def _op_core_type(self, op: LogicalOp) -> CoreType:
        if op.op_code in {TileOpCode.GEMM, TileOpCode.MMAD, TileOpCode.CONV2D, TileOpCode.CONV3D,
                          TileOpCode.SPARSE_CUBE_LOAD}:
            return CoreType.AIC
        return CoreType.AIV

    def _add_data_transfer(self, src_mem: MemLoc, dst_mem: MemLoc, data_size: float):
        path = MemLoc.path_name(src_mem, dst_mem)
        self.data_transfer[path] = self.data_transfer.get(path, 0.0) + data_size

    def _record_whitebox_cost(
        self,
        op: TileOpEntity,
        duration,
        *,
        version: int | None = None,
        memory_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        memory_access = list(memory_records or [])
        for path, data_size in (duration.data_transfer or {}).items():
            memory_access.append(self._memory_record(None, path[0], path[1], data_size, None, reason="tileop_costmodel"))
        record = {
            "name": str(op.magic),
            "op_code": op.opcode.value,
            "inputs": [self._whitebox_tensor(tensor) for tensor in op.i_operand],
            "outputs": [self._whitebox_tensor(tensor) for tensor in op.o_operand],
            "cycles": duration.cycles,
            "latency_us": duration.latency,
            "memory_access": memory_access,
            "unit_latency": {
                unit.desc if isinstance(unit, CoreUnit) else str(unit): value
                for unit, value in (duration.unit_latency or {}).items()
            },
            "data_transfer": {
                MemLoc.path_name(path): data_size
                for path, data_size in (duration.data_transfer or {}).items()
            },
            "version": version,
            "model_type": TileOpType.PLAIN.value,
            "core_num": op.context.core_num if op.context is not None else None,
            "metadata": dict(duration.metadata or {}),
        }
        self.whitebox_costmodel.append(record)
        return record

    def _whitebox_tensor(self, tensor: TileEntity) -> dict[str, Any]:
        return {
            "name": str(tensor.magic),
            "shape": list(tensor.shape),
            "dtype": tensor.data_type_str.desc,
            "mem_loc": tensor.buffer_type.value,
            "raw_name": str(tensor.raw_magic) if tensor.raw_magic is not None else "",
            "raw_shape": list(tensor.raw_shape or tensor.shape),
        }

    def _memory_record(
        self,
        tensor: TileEntity | None,
        src_mem: MemLoc,
        dst_mem: MemLoc,
        data_size: float,
        time_us: float | None,
        *,
        reason: str,
    ) -> dict[str, Any]:
        record = {
            "reason": reason,
            "path": MemLoc.path_name(src_mem, dst_mem),
            "src_mem": src_mem.value,
            "dst_mem": dst_mem.value,
            "bytes": data_size,
            "time_us": time_us,
        }
        if tensor is not None:
            record["tensor"] = self._whitebox_tensor(tensor)
        return record
