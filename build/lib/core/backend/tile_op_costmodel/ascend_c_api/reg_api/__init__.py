# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5/dav_c310 Ascend C register API lowerings."""

from ._instruction import lower_source_instruction
from .abs import lower_reg_abs
from .add import lower_reg_add
from .adds import lower_reg_adds
from .and_ import lower_reg_and
from .arange import lower_reg_arange
from .axpy import lower_reg_axpy
from .cast import lower_reg_cast
from .compare import lower_reg_compare
from .compare_scalar import lower_reg_compare_scalar
from .continuous import (
    build_structured_cce_inst,
    continuous_shape,
    evaluate_segment,
    evaluate_structured_segment,
    lower_continuous_binary,
    lower_continuous_compound_binary,
    lower_continuous_compound_unary,
    lower_continuous_duplicate,
    lower_continuous_scalar,
    lower_continuous_tensor_scalar,
    lower_continuous_unary,
    lower_mask_binary,
    lower_mask_scalar,
    lower_mask_unary,
    mask_state,
    mask_value,
    reg_value,
    require_count_overload,
    require_matching_ub_operands,
    require_ub_operands,
    repeat_geometry,
    scalar_value,
    tensor_value,
)
from .create_mask import lower_reg_create_mask
from .copy import lower_reg_copy
from .data_copy import lower_reg_data_copy
from .data_copy_un_align import lower_reg_data_copy_un_align
from .data_copy_un_align_post import lower_reg_data_copy_un_align_post
from .data_copy_un_align_pre import lower_reg_data_copy_un_align_pre
from .de_interleave import lower_reg_de_interleave
from .div import lower_reg_div
from .duplicate import lower_reg_duplicate
from .exp import lower_reg_exp
from .fused_exp_sub import lower_reg_fused_exp_sub
from .fused_mul_dst_add import lower_reg_fused_mul_dst_add
from .gather import lower_reg_gather
from .gather_mask import lower_reg_gather_mask
from .interleave import lower_reg_interleave
from .ln import lower_reg_ln
from .leaky_relu import lower_reg_leaky_relu
from .load_align import lower_reg_load_align
from .load_un_align import lower_reg_load_un_align
from .load_un_align_pre import lower_reg_load_un_align_pre
from .local_mem_bar import lower_reg_local_mem_bar
from .log import lower_reg_log
from .log10 import lower_reg_log10
from .mask_and import lower_reg_mask_and
from .mask_de_interleave import lower_reg_mask_de_interleave
from .mask_gen_with_reg_tensor import lower_reg_mask_gen_with_reg_tensor
from .mask_interleave import lower_reg_mask_interleave
from .mask_not import lower_reg_mask_not
from .mask_or import lower_reg_mask_or
from .mask_pack import lower_reg_mask_pack
from .mask_un_pack import lower_reg_mask_un_pack
from .mask_xor import lower_reg_mask_xor
from .max import lower_reg_max
from .maxs import lower_reg_maxs
from .min import lower_reg_min
from .mins import lower_reg_mins
from .mul import lower_reg_mul
from .mul_add_dst import lower_reg_mul_add_dst
from .muls import lower_reg_muls
from .move_mask import lower_reg_move_mask
from .neg import lower_reg_neg
from .not_ import lower_reg_not
from .or_ import lower_reg_or
from .pack import lower_reg_pack
from .pair_reduce_sum import lower_reg_pair_reduce_sum
from .reduce_max import lower_reg_reduce_max
from .reduce_max_with_data_block import lower_reg_reduce_max_with_data_block
from .reduce_min import lower_reg_reduce_min
from .reduce_min_with_data_block import lower_reg_reduce_min_with_data_block
from .reduce_sum import lower_reg_reduce_sum
from .reduce_sum_with_data_block import lower_reg_reduce_sum_with_data_block
from .reduce_tensor import lower_tensor_reduce
from .scatter import lower_reg_scatter
from .select import lower_reg_select
from .shift_left import lower_reg_shift_left
from .shift_lefts import lower_reg_shift_lefts
from .shift_right import lower_reg_shift_right
from .shift_rights import lower_reg_shift_rights
from .sqrt import lower_reg_sqrt
from .store_align import lower_reg_store_align
from .store_un_align import lower_reg_store_un_align
from .store_un_align_post import lower_reg_store_un_align_post
from .sub import lower_reg_sub
from .truncate import lower_reg_truncate
from .un_pack import lower_reg_un_pack
from .update_mask import lower_reg_update_mask
from .xor import lower_reg_xor

__all__ = [
    "build_structured_cce_inst",
    "continuous_shape",
    "evaluate_segment",
    "evaluate_structured_segment",
    "lower_continuous_binary",
    "lower_continuous_compound_binary",
    "lower_continuous_compound_unary",
    "lower_continuous_duplicate",
    "lower_continuous_scalar",
    "lower_continuous_tensor_scalar",
    "lower_continuous_unary",
    "lower_mask_binary",
    "lower_mask_scalar",
    "lower_mask_unary",
    "lower_reg_abs",
    "lower_reg_add",
    "lower_reg_adds",
    "lower_reg_and",
    "lower_reg_arange",
    "lower_reg_axpy",
    "lower_reg_cast",
    "lower_reg_compare",
    "lower_reg_compare_scalar",
    "lower_reg_copy",
    "lower_reg_create_mask",
    "lower_reg_data_copy",
    "lower_reg_data_copy_un_align",
    "lower_reg_data_copy_un_align_post",
    "lower_reg_data_copy_un_align_pre",
    "lower_reg_de_interleave",
    "lower_reg_div",
    "lower_reg_duplicate",
    "lower_reg_exp",
    "lower_reg_fused_exp_sub",
    "lower_reg_fused_mul_dst_add",
    "lower_reg_gather",
    "lower_reg_gather_mask",
    "lower_reg_interleave",
    "lower_reg_ln",
    "lower_reg_leaky_relu",
    "lower_reg_load_align",
    "lower_reg_load_un_align",
    "lower_reg_load_un_align_pre",
    "lower_reg_local_mem_bar",
    "lower_reg_log",
    "lower_reg_log10",
    "lower_reg_mask_and",
    "lower_reg_mask_de_interleave",
    "lower_reg_mask_gen_with_reg_tensor",
    "lower_reg_mask_interleave",
    "lower_reg_mask_not",
    "lower_reg_mask_or",
    "lower_reg_mask_pack",
    "lower_reg_mask_un_pack",
    "lower_reg_mask_xor",
    "lower_reg_max",
    "lower_reg_maxs",
    "lower_reg_min",
    "lower_reg_mins",
    "lower_reg_mul",
    "lower_reg_mul_add_dst",
    "lower_reg_muls",
    "lower_reg_move_mask",
    "lower_reg_neg",
    "lower_reg_not",
    "lower_reg_or",
    "lower_reg_pack",
    "lower_reg_pair_reduce_sum",
    "lower_reg_reduce_max",
    "lower_reg_reduce_max_with_data_block",
    "lower_reg_reduce_min",
    "lower_reg_reduce_min_with_data_block",
    "lower_reg_reduce_sum",
    "lower_reg_reduce_sum_with_data_block",
    "lower_reg_scatter",
    "lower_reg_select",
    "lower_reg_shift_left",
    "lower_reg_shift_lefts",
    "lower_reg_shift_right",
    "lower_reg_shift_rights",
    "lower_reg_sqrt",
    "lower_reg_store_align",
    "lower_reg_store_un_align",
    "lower_reg_store_un_align_post",
    "lower_reg_sub",
    "lower_reg_truncate",
    "lower_reg_un_pack",
    "lower_reg_update_mask",
    "lower_reg_xor",
    "lower_source_instruction",
    "lower_tensor_reduce",
    "mask_state",
    "mask_value",
    "reg_value",
    "require_count_overload",
    "require_matching_ub_operands",
    "require_ub_operands",
    "repeat_geometry",
    "scalar_value",
    "tensor_value",
]
