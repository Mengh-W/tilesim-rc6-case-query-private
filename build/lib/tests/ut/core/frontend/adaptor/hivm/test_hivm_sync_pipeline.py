from core.frontend.adaptor.hivm.vf_lowering import _lower_hivm_vf_call
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""
Validate HIVM sync parsing into TS-MIR.
"""

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, EvalConfig, ResolvedBackend, resolve_backend
from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from core.common.vinst import VInst
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.frontend.adaptor.hivm.hivm_parser import parse_vector_function_instructions
from core.frontend.adaptor.mir_utils import OpNode
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp
from core.frontend.ir.mir.core import Module
from core.frontend.ir.vf.vf_ir import VfLoopOp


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

MINI_HIVM_DYNAMIC_SYNC_FLAG_MLIR = """
func.func @toy_dynamic_wait(%arg0: i32) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
  %c1_i32 = arith.constant 1 : i32
  %sum = arith.addi %arg0, %c1_i32 : i32
  %wait_flag = arith.extsi %sum : i32 to i64
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = %wait_flag
  return
}

func.func @toy_dynamic_set(%arg0: i32) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c1_i32 = arith.constant 1 : i32
  %other_sum = arith.addi %arg0, %c1_i32 : i32
  %set_flag = arith.extsi %other_sum : i32 to i64
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = %set_flag
  return
}
"""

MINI_HIVM_SCALAR_COVERAGE_MLIR = """
func.func @toy_scalar_coverage(%arg0: index) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %block = hivm.hir.get_block_idx -> i64
  %sub_block = hivm.hir.get_sub_block_idx -> i64
  %counter = hivm.hir.multi_buffer_counter -> i64
  hivm.hir.set_ctrl true at ctrl[48]
  %affine = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%arg0)[%c1]
  %ceil = arith.ceildivui %affine, %c2 : index
  %minimum = arith.minui %ceil, %c2 : index
  %float = arith.sitofp %minimum : index to f32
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

MINI_HIVM_SUBVIEW_SHAPE_MLIR = """
func.func @toy_subview() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i64 = arith.constant 0 : i64
  %src = hivm.hir.pointer_cast(%c0_i64) : memref<16x1024xf16, #hivm.address_space<gm>>
  %dst = hivm.hir.pointer_cast(%c0_i64) : memref<16x1024xf16, #hivm.address_space<ub>>
  %src_tile = memref.subview %src[0, 0] [16, 1024] [1, 1] : memref<16x1024xf16, #hivm.address_space<gm>> to memref<?x?xf16, #hivm.address_space<gm>>
  %dst_tile = memref.subview %dst[0, 0] [16, 1024] [1, 1] : memref<16x1024xf16, #hivm.address_space<ub>> to memref<?x?xf16, #hivm.address_space<ub>>
  hivm.hir.load ins(%src_tile : memref<?x?xf16, #hivm.address_space<gm>>) outs(%dst_tile : memref<?x?xf16, #hivm.address_space<ub>>)
  return
}
"""

MINI_HIVM_IF_ELSE_MLIR = """
func.func @toy_if_else() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
    %rem = arith.remsi %i, %c2_i32 : i32
    %cond = arith.cmpi eq, %rem, %c0_i32 : i32
    scf.if %cond {
      hivm.hir.pipe_barrier[<PIPE_MTE2>]
    } else {
      hivm.hir.pipe_barrier[<PIPE_MTE3>]
    }
  }
  return
}
"""

MINI_HIVM_RESULT_FOR_MLIR = """
func.func @toy_result_for() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c3_i32 = arith.constant 3 : i32
  %result = scf.for %i = %c0_i32 to %c3_i32 step %c1_i32 iter_args(%acc = %c0_i32) -> (i32) : i32 {
    hivm.hir.pipe_barrier[<PIPE_MTE2>]
    scf.yield %acc : i32
  }
  return
}
"""

MINI_HIVM_RESULT_IF_MLIR = """
func.func @toy_result_if() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c1_i32 = arith.constant 1 : i32
  %result = scf.if %c1_i32 -> (i32) {
    hivm.hir.pipe_barrier[<PIPE_MTE2>]
    scf.yield %c1_i32 : i32
  } else {
    hivm.hir.pipe_barrier[<PIPE_MTE3>]
    scf.yield %c1_i32 : i32
  }
  return
}
"""

MINI_HIVM_INTERNAL_CALL_MLIR = """
func.func @copy_helper(%arg0: memref<16x16xf16, #hivm.address_space<gm>>, %arg1: memref<16x16xf16, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.load ins(%arg0 : memref<16x16xf16, #hivm.address_space<gm>>) outs(%arg1 : memref<16x16xf16, #hivm.address_space<ub>>)
  return
}
func.func @call_entry() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0 = arith.constant 0 : i64
  %src = hivm.hir.pointer_cast(%c0) : memref<16x16xf16, #hivm.address_space<gm>>
  %dst = hivm.hir.pointer_cast(%c0) : memref<16x16xf16, #hivm.address_space<ub>>
  func.call @copy_helper(%src, %dst) : (memref<16x16xf16, #hivm.address_space<gm>>, memref<16x16xf16, #hivm.address_space<ub>>) -> ()
  return
}
"""

MINI_HIVM_EXTERNAL_AIC_CALLS_MLIR = """
func.func private @nd2nz_half(memref<?x?xf16, #hivm.address_space<gm>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>}
func.func private @mma_tile_half_to_float_tb(memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xf32, #hivm.address_space<cc>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>}
func.func private @fixpipe_nz2nd_float_to_half_4d_to_2d_gm(memref<?x?x?x?xf32, #hivm.address_space<cc>>, memref<?x?xf16, #hivm.address_space<gm>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>}
func.func @aic_entry() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIC>} {
  %c0 = arith.constant 0 : i64
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %src = hivm.hir.pointer_cast(%c0) : memref<32x64xf16, #hivm.address_space<gm>>
  %a = hivm.hir.pointer_cast(%c0) : memref<2x4x16x16xf16, #hivm.address_space<cbuf>>
  %b = hivm.hir.pointer_cast(%c0) : memref<4x2x16x16xf16, #hivm.address_space<cbuf>>
  %acc = hivm.hir.pointer_cast(%c0) : memref<2x2x16x16xf32, #hivm.address_space<cc>>
  %dst = hivm.hir.pointer_cast(%c0) : memref<32x32xf16, #hivm.address_space<gm>>
  call @nd2nz_half(%src, %a) : (memref<?x?xf16, #hivm.address_space<gm>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>) -> ()
  call @mma_tile_half_to_float_tb(%a, %b, %c0, %c32, %c64, %c32, %acc) : (memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xf32, #hivm.address_space<cc>>) -> ()
  call @fixpipe_nz2nd_float_to_half_4d_to_2d_gm(%acc, %dst) : (memref<?x?x?x?xf32, #hivm.address_space<cc>>, memref<?x?xf16, #hivm.address_space<gm>>) -> ()
  return
}
"""

MINI_HIVM_OUTLINED_VF_MLIR = """
func.func @vector_add_vf() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vf_mode = #hivm.vf_mode<SIMD>, parallel_mode = "simd"} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %src0 = hivm.hir.pointer_cast(%c0_i32) : memref<256xf32, #hivm.address_space<ub>>
  %src1 = hivm.hir.pointer_cast(%c0_i32) : memref<256xf32, #hivm.address_space<ub>>
  %dst = hivm.hir.pointer_cast(%c0_i32) : memref<256xf32, #hivm.address_space<ub>>
  scf.for %i = %c0_i32 to %c1_i32 step %c1_i32 : i32 {
    scf.if %c1_i32 {
      func.call @vector_add_vf_outlined_vf_2(%src0, %src1, %dst) {hivm.vector_function, no_inline} : (memref<256xf32, #hivm.address_space<ub>>, memref<256xf32, #hivm.address_space<ub>>, memref<256xf32, #hivm.address_space<ub>>) -> ()
    }
  }
  return
}
"""

MINI_HIVM_FULL_VF_MLIR = """
func.func @vector_add_vf_outlined_vf_2(%arg0: memref<256xf32, #hivm.address_space<ub>>, %arg1: memref<256xf32, #hivm.address_space<ub>>, %arg2: memref<256xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c256 = llvm.mlir.constant(256 : i32) : i32
  %c64 = llvm.mlir.constant(64 : i32) : i32
  cf.br ^bb1(%c0 : i32)
^bb1(%i: i32):
  %cond = arith.cmpi slt, %i, %c256 : i32
  cf.cond_br %cond, ^bb2, ^bb3
^bb2:
  %0 = "hivm_regbaseintrins.intr.hivm.vldsx1.v64f32"(%arg0, %c0, %c0, %c0) : (memref<256xf32, #hivm.address_space<ub>>, i32, i32, i32) -> vector<64xf32>
  %1 = "hivm_regbaseintrins.intr.hivm.vldsx1.v64f32"(%arg1, %c0, %c0, %c0) : (memref<256xf32, #hivm.address_space<ub>>, i32, i32, i32) -> vector<64xf32>
  %2 = "hivm_regbaseintrins.intr.hivm.pge.b32"(%c0, %c0) : (i32, i32) -> vector<256xi1>
  %3 = "hivm_regbaseintrins.intr.hivm.vadd.s.x"(%0, %1, %2) : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>
  "hivm_regbaseintrins.intr.hivm.vstsx1.v64f32"(%3, %arg2, %c0, %c0, %c0, %2) : (vector<64xf32>, memref<256xf32, #hivm.address_space<ub>>, i32, i32, i32, vector<256xi1>) -> ()
  %next = arith.addi %i, %c64 : i32
  cf.br ^bb1(%next : i32)
^bb3:
  return
}
""" + MINI_HIVM_OUTLINED_VF_MLIR.replace("func.call", "call")


def _mk_backend_config() -> ResolvedBackend:
    return resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(
            ArchName.N950PR_9599, aic_core_num=1, aiv_core_num=1
        ),
        eval_config=EvalConfig(),
    ))


def _task_ops(module: Module):
    return [
        node
        for task in module.funcs[0].body
        for node in getattr(task, "body", [])
        if isinstance(node, MirOp)
    ]


def test_hivm_cross_core_sync_block_lowers_to_mir_ops():
    module = build_mir_from_hivm(MINI_HIVM_CROSS_CORE_SYNC_MLIR, param=None, backend_config=_mk_backend_config())
    ops = _task_ops(module)

    assert [op.op for op in ops].count("ts.copy") == 2
    assert any(op.op == "ts.set_flag" and op.attrs.get("flag_id") == "block_0" for op in ops)
    assert any(op.op == "ts.wait_flag" and op.attrs.get("flag_id") == "block_0" for op in ops)


def test_hivm_intra_core_set_wait_lowers_to_mir_ops():
    module = build_mir_from_hivm(MINI_HIVM_INTRA_CORE_SYNC_MLIR, param=None, backend_config=_mk_backend_config())
    ops = _task_ops(module)

    assert any(op.op == "ts.set_flag" and op.attrs.get("flag_id") == "PIPE_MTE2_EVENT_ID0" for op in ops)
    assert any(op.op == "ts.wait_flag" and op.attrs.get("flag_id") == "PIPE_MTE2_EVENT_ID0" for op in ops)
    assert any(op.op == "ts.add" for op in ops)


def test_hivm_pipe_barrier_lowers_to_barrier_op():
    module = build_mir_from_hivm(MINI_HIVM_PIPE_BARRIER_MLIR, param=None, backend_config=_mk_backend_config())
    ops = _task_ops(module)

    assert [op.op for op in ops].count("ts.copy") == 2
    assert any(op.op == "ts.barrier" and op.attrs.get("pipe") == "PIPE_MTE2" for op in ops)


def test_hivm_pipe_all_barrier_lowers_to_barrier_op():
    module = build_mir_from_hivm(MINI_HIVM_PIPE_ALL_BARRIER_MLIR, param=None, backend_config=_mk_backend_config())
    ops = _task_ops(module)

    assert [op.op for op in ops].count("ts.copy") == 2
    assert [op.op for op in ops].count("ts.add") == 2
    assert any(op.op == "ts.barrier" and op.attrs.get("pipe") == "PIPE_ALL" for op in ops)


def test_hivm_dynamic_sync_flags_match_by_canonical_scalar_expression():
    module = build_mir_from_hivm(
        MINI_HIVM_DYNAMIC_SYNC_FLAG_MLIR, param=None, backend_config=_mk_backend_config()
    )
    ops = _task_ops(module)
    wait = next(op for op in ops if op.op == "ts.wait_flag")
    set_op = next(op for op in ops if op.op == "ts.set_flag")

    assert wait.attrs["flag_id"] == set_op.attrs["flag_id"]
    from core.common.static_expr import eval_static_expr
    assert eval_static_expr(wait.attrs["flag_id"][6:], {"arg0": 7}) == 8


def test_hivm_extracts_affine_and_control_scalar_operations():
    module = build_mir_from_hivm(
        MINI_HIVM_SCALAR_COVERAGE_MLIR, param=None, backend_config=_mk_backend_config()
    )
    ops = _task_ops(module)
    scalar_ops = [op for op in ops if op.op == "ts.scalar_aiv"]

    assert [op.attrs["raw_inst_name"] for op in scalar_ops] == [
        "hivm.hir.get_block_idx",
        "hivm.hir.get_sub_block_idx",
        "hivm.hir.multi_buffer_counter",
        "hivm.hir.set_ctrl",
        "affine.apply",
        "arith.ceildivui",
        "arith.minui",
        "arith.sitofp",
    ]


def test_hivm_parser_keeps_statements_after_outer_for():
    backend_config = _mk_backend_config()
    module = build_mir_from_hivm(MINI_HIVM_PARSE_BODY_KEEP_TAIL_MLIR, param=None, backend_config=backend_config)

    assert len(module.funcs[0].body) == 1, "Expected exactly one task"
    task = module.funcs[0].body[0]

    # Regression guard:
    # function body should keep both the outer scf.for and following top-level ops.
    assert isinstance(task.body[0], ForOp)
    tail_ops = [x for x in task.body if isinstance(x, MirOp)]
    assert [op.op for op in tail_ops] == ["ts.barrier", "ts.copy"]


def test_hivm_subview_preserves_bounded_tile_shape():
    module = build_mir_from_hivm(
        MINI_HIVM_SUBVIEW_SHAPE_MLIR, param=None, backend_config=_mk_backend_config()
    )
    copy = next(op for op in _task_ops(module) if op.op == "ts.copy")

    assert [list(effect.region.sizes) for effect in copy.effects] == [
        [16, 1024], [16, 1024],
    ]


def test_hivm_if_else_keeps_both_branches_and_evaluable_condition():
    module = build_mir_from_hivm(
        MINI_HIVM_IF_ELSE_MLIR, param=None, backend_config=_mk_backend_config()
    )
    task = module.funcs[0].body[0]
    loop = next(node for node in task.body if isinstance(node, ForOp))
    branch = next(node for node in loop.body if isinstance(node, IfOp))

    from core.common.static_expr import eval_static_expr
    for i in (-3,-2,0,1,2,3):
        assert eval_static_expr(branch.condition, {loop.index.name:i}) == (i % 2 == 0)
    assert [op.attrs["pipe"] for op in branch.then_body] == ["PIPE_MTE2"]
    assert [op.attrs["pipe"] for op in branch.else_body] == ["PIPE_MTE3"]


def test_hivm_result_producing_for_is_not_flattened():
    module = build_mir_from_hivm(
        MINI_HIVM_RESULT_FOR_MLIR, param=None, backend_config=_mk_backend_config()
    )
    task = module.funcs[0].body[0]
    loop = next(node for node in task.body if isinstance(node, ForOp))

    assert (loop.start, loop.end, loop.step) == (0, 3, 1)
    assert [op.attrs["pipe"] for op in loop.body] == ["PIPE_MTE2"]


def test_hivm_result_producing_if_keeps_branch_regions():
    module = build_mir_from_hivm(
        MINI_HIVM_RESULT_IF_MLIR, param=None, backend_config=_mk_backend_config()
    )
    task = module.funcs[0].body[0]
    branch = next(node for node in task.body if isinstance(node, IfOp))

    assert branch.condition == 1
    assert [op.attrs["pipe"] for op in branch.then_body] == ["PIPE_MTE2"]
    assert [op.attrs["pipe"] for op in branch.else_body] == ["PIPE_MTE3"]


def test_hivm_inlines_internal_call_and_emits_only_entry_task():
    module = build_mir_from_hivm(
        MINI_HIVM_INTERNAL_CALL_MLIR, param=None, backend_config=_mk_backend_config()
    )

    assert len(module.funcs[0].body) == 1
    assert module.funcs[0].body[0].name == "call_entry_task"
    assert [op.op for op in _task_ops(module)] == ["ts.copy"]


def test_hivm_summarizes_declaration_only_aic_calls():
    module = build_mir_from_hivm(
        MINI_HIVM_EXTERNAL_AIC_CALLS_MLIR, param=None, backend_config=_mk_backend_config()
    )

    assert len(module.funcs[0].body) == 1
    assert [op.op for op in _task_ops(module)] == ["ts.copy", "ts.gemm", "ts.fixpipe"]


def test_hivm_vf_structured_loops_preserve_nesting_and_trip_counts():
    lines = [
        "%c0 = llvm.mlir.constant(0 : i32) : i32",
        "%c2 = llvm.mlir.constant(2 : i32) : i32",
        "%c4 = llvm.mlir.constant(4 : i32) : i32",
        "%c1 = llvm.mlir.constant(1 : i32) : i32",
        "scf.for %i = %c0 to %c4 step %c1 : i32 {",
        '  %0 = "hivm_regbaseintrins.intr.hivm.vdups.z"(%c0) : (i32) -> vector<64xi32>',
        "  scf.for %j = %c0 to %c2 step %c1 : i32 {",
        '    %1 = "hivm_regbaseintrins.intr.hivm.vadd.s.x"(%0, %0) : (vector<64xi32>, vector<64xi32>) -> vector<64xi32>',
        "  }",
        '  %2 = "hivm_regbaseintrins.intr.hivm.vsub.s.x"(%0, %0) : (vector<64xi32>, vector<64xi32>) -> vector<64xi32>',
        "}",
    ]

    parsed = parse_vector_function_instructions(lines)
    assert [[count for _, count in item.loop_path] for item in parsed] == [
        [4], [4, 2], [4],
    ]

    node = OpNode(
        op_code=TileOpCode.VF_BEGIN,
        attrs={"_hivm_vf_call": {
            "callee": "nested_vf", "source_op": "hivm.vector_function",
            "opaque": False, "has_barrier": False, "_vf_formals": [],
            "_vf_instructions": [
                {
                    "inst": item.inst, "raw_name": item.raw_name,
                    "operands": item.operands, "results": item.results,
                    "operand_types": item.operand_types,
                    "result_types": item.result_types, "dtype": item.dtype,
                    "repeat": item.repeat,
                    "loop_path": [list(entry) for entry in item.loop_path],
                }
                for item in parsed
            ],
        }},
    )
    vf = _lower_hivm_vf_call(node, {})
    outer = vf.attrs["_vf_root"].body[0]
    assert isinstance(outer, VfLoopOp) and outer.count == 4
    inner = next(n for n in outer.body if isinstance(n, VfLoopOp))
    assert inner.count == 2
    assert any(getattr(n, 'inst', None) is VInst.VDUP for n in outer.body)
    assert any(getattr(n, 'inst', None) is VInst.VADD for n in inner.body)
    assert outer.body[-1].inst is VInst.VSUB


def test_hivm_adaptor_builds_ts_mir_directly():
    backend_config = _mk_backend_config()

    module = build_mir_from_hivm(MINI_HIVM_CROSS_CORE_SYNC_MLIR, param=None, backend_config=backend_config)

    assert isinstance(module, Module)
    assert module.funcs[0].name == "HIVM"
    assert module.funcs[0].body


def test_hivm_outlined_vector_function_lowers_to_ts_vf():
    module = build_mir_from_hivm(
        MINI_HIVM_OUTLINED_VF_MLIR, param=None, backend_config=_mk_backend_config()
    )
    task = module.funcs[0].body[0]
    loop = next(node for node in task.body if isinstance(node, ForOp))
    branch = next(node for node in loop.body if isinstance(node, IfOp))
    assert branch.condition == 1
    vf = next(node for node in branch.then_body if isinstance(node, MirOp) and node.op == "ts.vf")

    assert vf.attrs["_vf_config"] == {
        "callee": "vector_add_vf_outlined_vf_2",
        "source_op": "hivm.vector_function",
        "reason": "outlined_hivm_vf_body_not_present_in_dump",
        "opaque": True,
        "vf_mode": "SIMD",
        "parallel_mode": "simd",
        "has_barrier": False,
    }
    assert [value.name for value in vf.inputs] == ["%src0", "%src1", "%dst"]
    assert [effect.kind.value for effect in vf.effects] == ["read_write"] * 3
    segment = vf.attrs["_vf_root"]
    assert len(segment.body) == 1
    assert segment.body[0].inst is VInst.VPLACEHOLDER
    assert segment.body[0].config["callee"] == "vector_add_vf_outlined_vf_2"


def test_hivm_module_scope_vf_body_lowers_register_intrinsics():
    module = build_mir_from_hivm(
        MINI_HIVM_FULL_VF_MLIR, param=None, backend_config=_mk_backend_config()
    )

    # The outlined definition is metadata for the call, not a standalone task.
    assert len(module.funcs[0].body) == 1
    task = module.funcs[0].body[0]
    loop = next(node for node in task.body if isinstance(node, ForOp))
    branch = next(node for node in loop.body if isinstance(node, IfOp))
    vf = next(node for node in branch.then_body if isinstance(node, MirOp) and node.op == "ts.vf")
    segment = vf.attrs["_vf_root"]

    assert vf.attrs["_vf_config"]["body_present"] is True
    assert vf.attrs["_vf_config"]["opaque"] is False
    assert len(segment.body) == 1
    assert isinstance(segment.body[0], VfLoopOp)
    assert segment.body[0].count == 4
    loop_body = segment.body[0].body
    assert [item.inst for item in loop_body] == [
        VInst.VLDS, VInst.VLDS, VInst.PSET_B32, VInst.VADD, VInst.VSTS,
    ]
    assert not any(item.inst is VInst.VPLACEHOLDER for item in loop_body)
    assert loop_body[3].src[0] is loop_body[0].dst[0]
    assert loop_body[3].src[1] is loop_body[1].dst[0]
    assert loop_body[4].src[0] is loop_body[3].dst[0]
    assert [len(item.src) for item in loop_body] == [1, 1, 0, 3, 2]
    assert len(loop_body[4].dst) == 1
    for item in loop_body:
        for value in item.src + item.dst:
            assert value.attrs.get("dtype")
            assert value.attrs.get("mem_loc") or value.attrs.get("storage")
    assert loop_body[2].dst[0].attrs["storage"] == "PredicateRegister"
    assert loop_body[2].config["pattern"] == "PAT_ALL"


def test_hivm_vf_signature_types_prefer_result_dtype_over_predicate_dtype():
    line = (
        '%8 = "hivm_regbaseintrins.intr.hivm.vdups.z"(%scalar, %mask, %ctrl) '
        ': (f32, vector<256xi1>, i32) -> vector<64xf32>'
    )

    instruction = parse_vector_function_instructions([line])[0]
    assert instruction.operand_types == ["f32", "vector<256xi1>", "i32"]
    assert instruction.result_types == ["vector<64xf32>"]
    assert instruction.dtype == "f32"


def test_hivm_vf_parser_preserves_multi_result_projection_identity():
    line = (
        '%out = "hivm_regbaseintrins.intr.hivm.vadd.s.x"'
        '(%pair#0, %pair#1, %mask) '
        ': (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>'
    )

    instruction = parse_vector_function_instructions([line])[0]

    assert instruction.operands == ["%pair#0", "%pair#1", "%mask"]


def test_hivm_vf_shadowed_ssa_name_splits_register_and_memory_values():
    from core.backend.vf_costmodel.vf_program import vf_segment_to_entity

    node = OpNode(
        op_code=TileOpCode.VF_BEGIN,
        attrs={"_hivm_vf_call": {
            "callee": "shadowed_vf",
            "source_op": "hivm.vector_function",
            "opaque": False,
            "has_barrier": False,
            "_vf_formals": [],
            "_vf_instructions": [
                {
                    "inst": "VMASK", "raw_name": "pge.b32",
                    "operands": ["%count", "%zero"], "results": ["%7"],
                    "operand_types": ["i32", "i32"],
                    "result_types": ["vector<256xi1>"], "dtype": "i1", "repeat": 1,
                    "operand_constants": [0, 0],
                },
                {
                    "inst": "VLDS", "raw_name": "vldsx1.v64f32",
                    "operands": ["%7", "%zero", "%zero", "%zero"],
                    "results": ["%8"],
                    "operand_types": ["!llvm.ptr<6>", "i32", "i32", "i32"],
                    "result_types": ["vector<64xf32>"], "dtype": "f32", "repeat": 1,
                },
            ],
        }},
    )

    vf = _lower_hivm_vf_call(node, {})
    body = vf.attrs["_vf_root"].body

    assert body[0].dst[0].name == "%7"
    assert body[1].src[0].name == "%7__vf1"
    assert body[0].dst[0].attrs["mem_loc"] is MemLoc.REG
    assert body[1].src[0].attrs["mem_loc"] is MemLoc.UB
    vf_segment_to_entity(vf.attrs["_vf_root"])


def test_hivm_vf_s8_load_store_do_not_borrow_fp16_timing():
    node = OpNode(
        op_code=TileOpCode.VF_BEGIN,
        attrs={"_hivm_vf_call": {
            "callee": "s8_memory_vf",
            "source_op": "hivm.vector_function",
            "opaque": False,
            "has_barrier": False,
            "_vf_formals": [],
            "_vf_instructions": [
                {
                    "inst": "VLDS", "raw_name": "vldsx1.v32i8",
                    "operands": ["%src", "%zero", "%zero", "%zero"],
                    "results": ["%value"],
                    "operand_types": ["!llvm.ptr<6>", "i32", "i32", "i32"],
                    "result_types": ["vector<32xi8>"], "dtype": "i8", "repeat": 1,
                },
                {
                    "inst": "VSTS", "raw_name": "vstsx1.v32i8",
                    "operands": ["%value", "%dst", "%zero", "%zero", "%zero"],
                    "results": [],
                    "operand_types": ["vector<32xi8>", "!llvm.ptr<6>", "i32", "i32", "i32"],
                    "result_types": [], "dtype": "i8", "repeat": 1,
                },
            ],
        }},
    )

    vf = _lower_hivm_vf_call(node, {})
    body = vf.attrs["_vf_root"].body

    body = [n for n in body if n.inst in {VInst.VLDS, VInst.VSTS}]
    assert all("form" not in item.config and "timing_substitution" not in item.config for item in body)
    assert body[0].dst[0].attrs["dtype"] == "int8"
    assert body[1].src[0].attrs["dtype"] == "int8"


@pytest.mark.parametrize(("dtype", "vector_type"), [
    ("i8", "vector<256xi8>"),
    ("i16", "vector<128xi16>"),
])
def test_hivm_vf_narrow_integer_vdup_preserves_real_dtype(dtype, vector_type):
    node = OpNode(
        op_code=TileOpCode.VF_BEGIN,
        attrs={"_hivm_vf_call": {
            "callee": "narrow_vdup_vf",
            "source_op": "hivm.vector_function",
            "opaque": False,
            "has_barrier": False,
            "_vf_formals": [],
            "_vf_instructions": [{
                "inst": "VDUP", "raw_name": "vdups.z",
                "operands": ["%scalar", "%mask", "%ctrl"],
                "results": ["%value"],
                "operand_types": [dtype, "vector<256xi1>", "i32"],
                "result_types": [vector_type], "dtype": dtype, "repeat": 1,
            }],
        }},
    )

    vf = _lower_hivm_vf_call(node, {})
    duplicate = vf.attrs["_vf_root"].body[0]

    assert "form" not in duplicate.config
    assert "timing_substitution" not in duplicate.config
    assert duplicate.dst[0].attrs["dtype"] in {"int8", "int16"}


def test_hivm_a5_register_intrinsic_mapping_coverage():
    raw_names = [
        "vexp.x", "vexpdif.x", "vand.x", "vcmp.ne.s.z", "vcmp.lt.s.z",
        "vcvtff.f322f16.x", "vcadd.s.x",
    ]
    lines = [
        f'%{index} = "hivm_regbaseintrins.intr.hivm.{name}"(%arg0)'
        for index, name in enumerate(raw_names)
    ]

    assert [item.inst for item in parse_vector_function_instructions(lines)] == [
        "VEXP", "VEXPDIF", "VAND", "VCMP_NE", "VCMP_LT",
        "VCVT_F32_TO_F16", "VCADD",
    ]
