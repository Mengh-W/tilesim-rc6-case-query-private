# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.common.entity import (
    CoreType, DType, ResultKey,
)
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.common.log_format import logging
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel

logger = logging.getLogger(__name__)


def get_concat_dim(shapes: list):
    concat_dim = None
    sum_concat_dim = None
    n = len(shapes[0])
    for index in range(n):
        values = [shape[index] for shape in shapes[:-1]]
        if shapes[-1][index] == sum(values):
            concat_dim = index
            sum_concat_dim = shapes[-1][index]

    if concat_dim is None:
        concat_dim = 0
        sum_concat_dim = len(shapes[0])
        logger.warning("No valid concatenation dimension found, use default value 0 instead")
    return concat_dim, sum_concat_dim


class ConcatDModel(BasicOperatorModel):
    """ConcatD operator model using DataCopyPad (strided MTE copy) + double-buffer pipeline.

    Kernel source (concat_d_apt.cpp) uses:
    - DataCopyPad for CopyIn (strided GM->UB) and CopyOut (UB->GM)
    - Double-buffer (BUFFER_NUM=2) with MTE2||MTE3 overlap across tiles
    - No VEC stage: pure MTE2 + MTE3 pipeline

    Pipeline per tile: CopyIn (MTE2, strided DataCopyPad per input) -> EnQue ->
    DeQue -> CopyOut (MTE3) -> FreeTensor.  Queue management (EnQue/DeQue/FreeTensor)
    and kernel Init() add fixed overhead per tile and per kernel launch.
    """
    def __init__(self, input_precision: DType, output_precision: DType, **kwargs):
        super().__init__("ConcatDModel", CoreType.AIV, input_precision, output_precision)
        self.ub_size = 192 * 1024  # 192KB UB (910B4-1)
        self.index_reserved = 1024  # 1KB reserved for index space in UB
        self.buffer_num = 2        # BUFFER_NUM=2 double-buffer (halves effective tiling UB)
        # Per-copy head: each DataCopyPad call pays one GM round-trip before
        # streaming starts -- same magnitude as the "typical GM round-trip
        # latency (~1us)" noted in the swi_glu launch model
        # (op_model/swi_glu.py, KERNEL_ENTRY_US rationale).
        self.dma_head_us = 1.3

    def _mte2_per_call(self, volume, core_count, aicore, head_us):
        """MTE2 time for one strided DataCopyPad call via AICoreCostModel."""
        return head_us + aicore.time_mte2_aiv([volume], 0, core_count)

    def _mte3_per_call(self, volume, core_count, aicore, head_us):
        """MTE3 time for one DataCopyPad call via AICoreCostModel."""
        return head_us + aicore.time_mte3([volume], 0, core_count)

    @staticmethod
    def _launch_us(aicore, used_cores):
        """Kernel launch overhead: arc config kernel_launch_overhead
        (fixed_us + per_block_us * blocks), same accounting as add.py."""
        launch_cfg = aicore.arc_config.kernel_launch_overhead
        if launch_cfg is None:
            return 0.0
        return launch_cfg.fixed_us + launch_cfg.per_block_us * used_cores

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        concat_dim, sum_concat_dim = get_concat_dim(shapes)
        last_index = len(shapes[0]) - 1
        core_count = tiling_param[0].parallel_core_num if tiling_param else 1

        if concat_dim != last_index:
            return self._predict_non_last_dim(shapes, core_count, aicore)
        else:
            return self._predict_last_dim(shapes, core_count, aicore)

    @staticmethod
    def _compute_tile_params_last_dim(total_rows, cat_dim1, input_dim1s, dtype_size, ub_size, index_reserved, core_count):
        """Compute tiling parameters matching kernel (TilingUb + TilingBlock).

        Returns (per_core_input_volumes, per_core_output_volume, tiles_for_time)
        where per_core_input_volumes is a list of lists: for each input, the
        bytes each core handles per tile, and tiles_for_time is the effective
        number of tiles for pipeline overlap.
        """
        ub_elements = (ub_size - index_reserved) // dtype_size
        tile_rows = max(1, ub_elements // cat_dim1)
        tile_rows = min(tile_rows, total_rows)

        total_tiles_d0 = (total_rows + tile_rows - 1) // tile_rows

        if total_tiles_d0 >= core_count:
            # Enough dim0 tiles to fill all cores. uoDim0 > totalCoreNum/2 in
            # TilingBlock → blockSplitAxis=0, each core gets tiles on dim0 only.
            used_cores = min(total_tiles_d0, core_count)
            tiles_per_core = (total_tiles_d0 + used_cores - 1) // used_cores
            per_core_input_volumes = [
                [tile_rows * d1 * dtype_size for d1 in input_dim1s]
                for _ in range(used_cores)
            ]
            per_core_output_volume = tile_rows * cat_dim1 * dtype_size
            return per_core_input_volumes, per_core_output_volume, tiles_per_core, used_cores
        else:
            # Not enough dim0 tiles: dim1 split (TilingBlock else branch).
            # Split cat_dim1 across cores: each core handles cat_dim1 / n cores.
            # In dim1 split, every core processes all rows and a subset of cols.
            rows_used = total_tiles_d0
            left_cores = core_count // rows_used
            tile_cols_split = cat_dim1  # ubFactorDim1 before split

            # The while loop in TilingBlock halves ubFactorDim1 for more parallelism.
            # It checks uoDim1 (tile count in dim1) < left_cores, not total tiles < core_count.
            uo_dim1 = 1  # initially 1 (no split)
            bpe = tile_cols_split * dtype_size
            while uo_dim1 < left_cores and bpe >= 256 and \
                    tile_cols_split * tile_rows >= 64 * 256 // 2:
                tile_cols_split //= 2
                # Align to 16 elements (everyBlockNumber)
                tile_cols_split = (tile_cols_split // 16) * 16
                if tile_cols_split < 16:
                    tile_cols_split = 16
                uo_dim1 = (cat_dim1 + tile_cols_split - 1) // tile_cols_split
                bpe = tile_cols_split * dtype_size

            cols_used = uo_dim1
            used_cores = min(rows_used * cols_used, core_count)

            # Distribute each input's dim1 across the split: compute per-core copy volumes.
            # With dim1 split, each core copies only its assigned column range for each input.
            input_dims = input_dim1s  # dim1 for each input
            per_core_input_volumes = []
            for row_idx in range(rows_used):
                for col_idx in range(cols_used):
                    col_start = col_idx * tile_cols_split
                    col_end = min(col_start + tile_cols_split, cat_dim1)
                    vols = []
                    cur = 0
                    for dim1 in input_dims:
                        seg_start = max(0, col_start - cur)
                        seg_end = max(0, min(dim1, col_end - cur))
                        if seg_end > seg_start:
                            vols.append(tile_rows * (seg_end - seg_start) * dtype_size)
                        cur += dim1
                    per_core_input_volumes.append(vols)
                    if not vols:
                        per_core_input_volumes[-1] = [0]

            per_core_output_volume = tile_rows * tile_cols_split * dtype_size
            tiles_per_core = 1  # one dim0 tile per core in dim1-split mode
            return per_core_input_volumes, per_core_output_volume, tiles_per_core, used_cores

    def _predict_last_dim(self, shapes, core_count, aicore):
        """Last-dim concat: all inputs per tile, double-buffer pipeline."""
        dtype_size = self.input_precision.size

        total_rows = 1
        for i in range(len(shapes[0]) - 1):
            total_rows *= shapes[0][i]

        input_dim1s = [s[-1] for s in shapes[:-1]]
        cat_dim1 = shapes[-1][-1]

        input_volumes, output_volume, tiles_per_core, used_cores = \
            self._compute_tile_params_last_dim(
                total_rows, cat_dim1, input_dim1s, dtype_size,
                self.ub_size // self.buffer_num, self.index_reserved, core_count)

        # Compute worst-core time: the core with max MTE2+MTE3 time
        max_core_mte2 = 0
        max_core_mte3 = 0
        for vols in input_volumes:
            mte2 = sum(self._mte2_per_call(v, used_cores, aicore, self.dma_head_us)
                       for v in vols if v > 0)
            mte3 = self._mte3_per_call(output_volume, used_cores, aicore, self.dma_head_us)
            max_core_mte2 = max(max_core_mte2, mte2)
            max_core_mte3 = max(max_core_mte3, mte3)

        # Double-buffer pipeline overlap across tiles
        if tiles_per_core <= 1:
            core_time = max_core_mte2 + max_core_mte3
        else:
            core_time = (max_core_mte2
                         + (tiles_per_core - 1) * max(max_core_mte2, max_core_mte3)
                         + max_core_mte3)

        return {
            ResultKey.CORE_TIME: core_time,
            ResultKey.VEC_TIME: 0,
            ResultKey.MTE2_TIME_AIV: max_core_mte2 * tiles_per_core,
            ResultKey.MTE3_TIME: max_core_mte3 * tiles_per_core,
            ResultKey.L2_MISS_RATE: 1,
        }

    def _predict_non_last_dim(self, shapes, core_count, aicore):
        """Non-last-dim concat: all inputs per tile (kernel's CopyIn loop)."""
        dtype_size = self.input_precision.size
        cols = shapes[0][-1]
        tensor_num = len(shapes) - 1

        total_rows_in_concat_dim = shapes[-1][0]

        ub_elements = (self.ub_size // self.buffer_num - self.index_reserved) // dtype_size
        tile_rows = max(1, ub_elements // cols)
        tile_rows = min(tile_rows, total_rows_in_concat_dim)

        total_tiles = (total_rows_in_concat_dim + tile_rows - 1) // tile_rows
        used_cores = min(total_tiles, core_count) if core_count > 0 else 1
        tiles_per_core = (total_tiles + used_cores - 1) // used_cores

        # Per-input copy volumes for one tile.  The kernel's CopyIn loop
        # (concat_d_apt.cpp) iterates ALL tensorNum inputs on every tile; an
        # input whose row range does not intersect the tile contributes no
        # data but still pays the per-call DataCopyPad head (queue + GM
        # round-trip).  A tile covering output rows [r0, r0+tile_rows) maps
        # to a row range inside each input (inputs stacked along concat dim),
        # so each input contributes only its own rows.
        input_rows = [s[0] for s in shapes[:-1]]
        r0 = max(0, min((total_tiles - 1) * tile_rows,
                        total_rows_in_concat_dim - tile_rows))
        tile_vols = []
        cur = 0
        for in_r in input_rows:
            seg = max(0, min(r0 + tile_rows, cur + in_r) - max(r0, cur))
            tile_vols.append(seg * cols * dtype_size)
            cur += in_r

        mte2_tile = sum(
            self._mte2_per_call(v, used_cores, aicore, self.dma_head_us)
            for v in tile_vols
        )

        mte3_volume = tile_rows * cols * dtype_size
        mte3_tile = self._mte3_per_call(mte3_volume, used_cores, aicore, self.dma_head_us)

        if tiles_per_core <= 1:
            core_time = mte2_tile + mte3_tile
        else:
            core_time = (mte2_tile
                         + (tiles_per_core - 1) * max(mte2_tile, mte3_tile)
                         + mte3_tile)
        core_time += self._launch_us(aicore, used_cores)

        return {
            ResultKey.CORE_TIME: core_time,
            ResultKey.VEC_TIME: 0,
            ResultKey.MTE2_TIME_AIV: mte2_tile * tiles_per_core,
            ResultKey.MTE3_TIME: mte3_tile * tiles_per_core,
            ResultKey.L2_MISS_RATE: 1,
        }
