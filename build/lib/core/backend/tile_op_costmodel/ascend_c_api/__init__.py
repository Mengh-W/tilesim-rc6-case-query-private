# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

# Register the A2/A3 composite implementations alongside the A5 modules.
from . import high_level_extra  # noqa: F401 -- register A2/A3 handlers
from .abs import ascend_c_api_abs
from .add import ascend_c_api_add
from .adds import ascend_c_api_adds
from .arith_progression import ascend_c_api_arith_progression
from .block_reduce_max import ascend_c_api_block_reduce_max
from .block_reduce_min import ascend_c_api_block_reduce_min
from .block_reduce_sum import ascend_c_api_block_reduce_sum
from .brcb import ascend_c_api_brcb
from .cast import ascend_c_api_cast
from .compare import ascend_c_api_compare
from .compare_scalar import ascend_c_api_compare_scalar
from .copy import ascend_c_api_copy
from .cce_costmodel import CceCostResult, evaluate_cce_latency, predict_cce_cycles
from .data_cache_clean_and_invalid import ascend_c_api_data_cache_clean_and_invalid
from .data_copy import ascend_c_api_data_copy
from .data_copy_pad import ascend_c_api_data_copy_pad
from .data_copy_ub2ub import ascend_c_api_data_copy_ub2ub
from .div import ascend_c_api_div
from .duplicate import ascend_c_api_duplicate
from .exp import ascend_c_api_exp, ascend_c_api_exp_high_level
from .extract import ascend_c_api_extract
from .fixpipe import ascend_c_api_fixpipe
from .gather_mask import ascend_c_api_gather_mask
from .init_global_memory import ascend_c_api_init_global_memory
from .layer_norm import ascend_c_api_layer_norm
from .leaky_relu import ascend_c_api_leaky_relu
from .ln import ascend_c_api_ln
from .log import ascend_c_api_log
from .load_data import ascend_c_api_load_data
from .load_data_with_transpose import ascend_c_api_load_data_with_transpose
from .matmul import (
    ascend_c_api_matmul_end,
    ascend_c_api_matmul_get_tensor_c,
    ascend_c_api_matmul_iterate,
    ascend_c_api_matmul_iterate_all,
    ascend_c_api_matmul_set_bias,
    ascend_c_api_matmul_set_org_shape,
    ascend_c_api_matmul_set_single_shape,
    ascend_c_api_matmul_set_tensor_a,
    ascend_c_api_matmul_set_tensor_b,
    ascend_c_api_matmul_wait_iterate_all,
)
from .max import ascend_c_api_max
from .maxs import ascend_c_api_maxs
from .min import ascend_c_api_min
from .mins import ascend_c_api_mins
from .metadata import (
    ascend_c_api_asc_syncthreads,
    ascend_c_api_cross_core_barrier,
    ascend_c_api_cross_core_set_flag,
    ascend_c_api_cross_core_wait_flag,
    ascend_c_api_metadata,
    ascend_c_api_scalar_helper,
    ascend_c_api_vf_call,
)
from .mmad import ascend_c_api_mmad
from .mrg_sort import ascend_c_api_mrg_sort
from .mul import ascend_c_api_mul
from .muls import ascend_c_api_muls
from .normalize import ascend_c_api_normalize
from .pipe_barrier import ascend_c_api_pipe_barrier
from .power import ascend_c_api_power
from .reduce_max import ascend_c_api_reduce_max
from .reduce_min import ascend_c_api_reduce_min
from .reduce_sum import ascend_c_api_reduce_sum
from .relu import ascend_c_api_relu
from .reset_mask import ascend_c_api_reset_mask
from .select import ascend_c_api_select
from .select_with_bytes_mask import ascend_c_api_select_with_bytes_mask
from .set_atomic_add import ascend_c_api_set_atomic_add
from .set_atomic_max import ascend_c_api_set_atomic_max
from .set_atomic_min import ascend_c_api_set_atomic_min
from .set_atomic_none import ascend_c_api_set_atomic_none
from .set_cmp_mask import ascend_c_api_set_cmp_mask
from .set_flag import ascend_c_api_set_flag
from .set_fmatrix import ascend_c_api_set_fmatrix
from .set_hf32 import ascend_c_api_set_hf32
from .set_hf32_mode import ascend_c_api_set_hf32_mode
from .set_l2_cache_hint import ascend_c_api_set_l2_cache_hint
from .set_load_data_repeat import ascend_c_api_set_load_data_repeat
from .set_mask import ascend_c_api_set_mask
from .set_mask_count import ascend_c_api_set_mask_count
from .set_mask_norm import ascend_c_api_set_mask_norm
from .set_vector_mask import ascend_c_api_set_vector_mask
from .sigmoid import ascend_c_api_sigmoid
from .softmax import ascend_c_api_softmax
from .softmax_flash_v2 import ascend_c_api_softmax_flash_v2
from .sort import ascend_c_api_sort
from .sort32 import ascend_c_api_sort32
from .sqrt import ascend_c_api_sqrt
from .sub import ascend_c_api_sub
from .swish import ascend_c_api_swish
from .rsqrt import ascend_c_api_rsqrt
from .gelu import ascend_c_api_gelu
from .get_acc_val import ascend_c_api_get_acc_val
from .set_value import ascend_c_api_set_value
from .scalar_expr import ascend_c_scalar_expr
from .sync_all import ascend_c_api_sync_all
from .transpose import ascend_c_api_transpose
from .tanh import ascend_c_api_tanh
from .topk import ascend_c_api_topk
from .trans_data_to_5hd import ascend_c_api_trans_data_to_5hd
from .wait_flag import ascend_c_api_wait_flag
from .whole_reduce_max import ascend_c_api_whole_reduce_max
from .whole_reduce_min import ascend_c_api_whole_reduce_min
from .whole_reduce_sum import ascend_c_api_whole_reduce_sum
from .vector_ops import (
    ascend_c_api_broadcast,
    ascend_c_api_reduce_last_dim,
    ascend_c_api_simple_vec,
    ascend_c_api_vec_dup,
)

__all__ = [
    "ascend_c_api_rsqrt",
    "ascend_c_api_gelu",
    "ascend_c_api_get_acc_val",
    "ascend_c_api_set_value",
    "ascend_c_scalar_expr",
    "CceCostResult",
    "ascend_c_api_abs",
    "ascend_c_api_add",
    "ascend_c_api_adds",
    "ascend_c_api_arith_progression",
    "ascend_c_api_block_reduce_max",
    "ascend_c_api_block_reduce_min",
    "ascend_c_api_block_reduce_sum",
    "ascend_c_api_brcb",
    "ascend_c_api_cast",
    "ascend_c_api_compare",
    "ascend_c_api_compare_scalar",
    "ascend_c_api_copy",
    "ascend_c_api_cross_core_barrier",
    "ascend_c_api_cross_core_set_flag",
    "ascend_c_api_cross_core_wait_flag",
    "ascend_c_api_data_cache_clean_and_invalid",
    "ascend_c_api_data_copy",
    "ascend_c_api_data_copy_pad",
    "ascend_c_api_data_copy_ub2ub",
    "ascend_c_api_div",
    "ascend_c_api_duplicate",
    "ascend_c_api_exp",
    "ascend_c_api_exp_high_level",
    "ascend_c_api_extract",
    "ascend_c_api_fixpipe",
    "ascend_c_api_gather_mask",
    "ascend_c_api_init_global_memory",
    "ascend_c_api_layer_norm",
    "ascend_c_api_leaky_relu",
    "ascend_c_api_ln",
    "ascend_c_api_log",
    "ascend_c_api_load_data",
    "ascend_c_api_load_data_with_transpose",
    "ascend_c_api_matmul_end",
    "ascend_c_api_matmul_get_tensor_c",
    "ascend_c_api_matmul_iterate",
    "ascend_c_api_matmul_iterate_all",
    "ascend_c_api_matmul_set_bias",
    "ascend_c_api_matmul_set_org_shape",
    "ascend_c_api_matmul_set_single_shape",
    "ascend_c_api_matmul_set_tensor_a",
    "ascend_c_api_matmul_set_tensor_b",
    "ascend_c_api_matmul_wait_iterate_all",
    "ascend_c_api_max",
    "ascend_c_api_maxs",
    "ascend_c_api_min",
    "ascend_c_api_mins",
    "ascend_c_api_metadata",
    "ascend_c_api_mmad",
    "ascend_c_api_mrg_sort",
    "ascend_c_api_mul",
    "ascend_c_api_muls",
    "ascend_c_api_normalize",
    "ascend_c_api_pipe_barrier",
    "ascend_c_api_power",
    "ascend_c_api_reduce_max",
    "ascend_c_api_reduce_min",
    "ascend_c_api_reduce_sum",
    "ascend_c_api_relu",
    "ascend_c_api_reset_mask",
    "ascend_c_api_select",
    "ascend_c_api_select_with_bytes_mask",
    "ascend_c_api_set_atomic_add",
    "ascend_c_api_set_atomic_max",
    "ascend_c_api_set_atomic_min",
    "ascend_c_api_set_atomic_none",
    "ascend_c_api_set_cmp_mask",
    "ascend_c_api_set_flag",
    "ascend_c_api_set_fmatrix",
    "ascend_c_api_set_hf32",
    "ascend_c_api_set_hf32_mode",
    "ascend_c_api_set_l2_cache_hint",
    "ascend_c_api_set_load_data_repeat",
    "ascend_c_api_set_mask",
    "ascend_c_api_set_mask_count",
    "ascend_c_api_set_mask_norm",
    "ascend_c_api_set_vector_mask",
    "ascend_c_api_sigmoid",
    "ascend_c_api_softmax",
    "ascend_c_api_softmax_flash_v2",
    "ascend_c_api_sort",
    "ascend_c_api_sort32",
    "ascend_c_api_sqrt",
    "ascend_c_api_asc_syncthreads",
    "ascend_c_api_scalar_helper",
    "ascend_c_api_sub",
    "ascend_c_api_swish",
    "ascend_c_api_sync_all",
    "ascend_c_api_transpose",
    "ascend_c_api_tanh",
    "ascend_c_api_topk",
    "ascend_c_api_trans_data_to_5hd",
    "ascend_c_api_wait_flag",
    "ascend_c_api_vf_call",
    "ascend_c_api_broadcast",
    "ascend_c_api_cast",
    "ascend_c_api_reduce_last_dim",
    "ascend_c_api_simple_vec",
    "ascend_c_api_vec_dup",
    "ascend_c_api_whole_reduce_max",
    "ascend_c_api_whole_reduce_min",
    "ascend_c_api_whole_reduce_sum",
    "evaluate_cce_latency",
    "predict_cce_cycles",
]
