module {
func.func @triton_flex_attention_fwd_mask_out_2_mix_aic(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg10: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg11: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg12: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg13: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg14: i32, %arg15: i32, %arg16: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false]> : vector<17xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c3_i64 = arith.constant 3 : i64
  %c2_i64 = arith.constant 2 : i64
  %c3_i64_0 = arith.constant 3 : i64
  %c2_i64_1 = arith.constant 2 : i64
  %c0_i64 = arith.constant 0 : i64
  %c0_i64_2 = arith.constant 0 : i64
  %c0_i64_3 = arith.constant 0 : i64
  %c0_i64_4 = arith.constant 0 : i64
  %c49152_i64 = arith.constant 49152 : i64
  %c40960_i64 = arith.constant 40960 : i64
  %c32768_i64 = arith.constant 32768 : i64
  %c24576_i64 = arith.constant 24576 : i64
  %c16384_i64 = arith.constant 16384 : i64
  %c8192_i64 = arith.constant 8192 : i64
  %c0_i64_5 = arith.constant 0 : i64
  %c16_i32 = arith.constant 16 : i32
  %c1048576_i32 = arith.constant 1048576 : i32
  %c131072_i32 = arith.constant 131072 : i32
  %c64_i32 = arith.constant 64 : i32
  %c4_i32 = arith.constant 4 : i32
  %c8_i32 = arith.constant 8 : i32
  %c32_i32 = arith.constant 32 : i32
  %c2_i32 = arith.constant 2 : i32
  %c128_i32 = arith.constant 128 : i32
  %c0_i32 = arith.constant 0 : i32
  %c1024_i32 = arith.constant 1024 : i32
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.000000e+00 : f16
  %c0 = arith.constant 0 : index
  %true = arith.constant true
  %c1_i32 = arith.constant 1 : i32
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg14, %arg15 : i32
  %1 = arith.muli %0, %arg16 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg16, %arg15 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg14 : i32
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 3
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 6
  %7 = arith.index_cast %2 : i64 to index
  %8 = affine.apply affine_map<()[s0] -> (s0 * 81920)>()[%7]
  %view = memref.view %arg2[%8][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  %9 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 16384)>()[%7]
  %view_6 = memref.view %arg2[%9][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf16, #hivm.address_space<gm>>
  %10 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 24576)>()[%7]
  %view_7 = memref.view %arg2[%10][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  %11 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 40960)>()[%7]
  %view_8 = memref.view %arg2[%11][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  %12 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 57344)>()[%7]
  %view_9 = memref.view %arg2[%12][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf16, #hivm.address_space<gm>>
  %13 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 65536)>()[%7]
  %view_10 = memref.view %arg2[%13][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
  hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
  scf.for %arg17 = %6 to %c1024_i32 step %arg14  : i32 {
    %14 = arith.remsi %arg17, %c32_i32 : i32
    %15 = arith.divsi %arg17, %c32_i32 : i32
    %16 = arith.divsi %15, %c8_i32 : i32
    %17 = arith.remsi %15, %c8_i32 : i32
    %18 = arith.remsi %16, %c4_i32 : i32
    %19 = arith.muli %16, %c1048576_i32 : i32
    %20 = arith.index_cast %19 : i32 to index
    %21 = arith.muli %17, %c131072_i32 : i32
    %22 = arith.index_cast %21 : i32 to index
    %23 = arith.muli %18, %c1048576_i32 : i32
    %24 = arith.index_cast %23 : i32 to index
    %25 = arith.muli %14, %c64_i32 : i32
    %26 = arith.divsi %14, %c2_i32 : i32
    %27 = arith.muli %26, %c16_i32 : i32
    %28 = arith.index_cast %25 : i32 to index
    %29 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 64)>()[%20, %22, %28]
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%29], sizes: [64, 64], strides: [64, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
    %30 = hivm.hir.pointer_cast(%c0_i64_5) : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
    %cast = memref.cast %30 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
    %31 = affine.max affine_map<()[s0] -> (2048, s0)>()[%28]
    %32 = affine.min affine_map<()[s0, s1] -> (s1 + 64, s0)>()[%31, %28]
    %33 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%32, %28]
    %34 = arith.cmpi slt, %33, %c64 : index
    %subview = memref.subview %reinterpret_cast[0, 0] [%33, 64] [1, 1] : memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
    %35 = affine.apply affine_map<()[s0, s1] -> ((s0 - s1 + 15) floordiv 16)>()[%32, %28]
    %subview_11 = memref.subview %30[0, 0, 0, 0] [4, %35, 16, 16] [1, 1, 1, 1] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>>
    %cast_12 = memref.cast %subview_11 : memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
    scf.if %34 {
      hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
      %collapse_shape = memref.collapse_shape %30 [[0, 1, 2, 3]] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> into memref<4096xf16, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
      hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<4096xf16, #hivm.address_space<cbuf>>)
      hivm.hir.pipe_barrier[<PIPE_MTE2>]
    } {hivm.unlikely_condition}
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.nd2nz {dst_continuous} ins(%subview : memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_12 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
    %36 = arith.index_cast %27 : i32 to index
    %37 = arith.index_cast %26 : i32 to index
    %reinterpret_cast_13 = memref.reinterpret_cast %arg8 to offset: [%37], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %38 = memref.load %reinterpret_cast_13[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %39 = arith.muli %38, %c2_i32 : i32
    %40 = arith.minsi %39, %c32_i32 : i32
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
    scf.for %arg18 = %c0_i32 to %40 step %c1_i32  : i32 {
      %42 = arith.index_cast %arg18 : i32 to index
      %43 = arith.index_cast %c0_i32 : i32 to index
      %44 = arith.index_cast %40 : i32 to index
      %45 = arith.index_cast %c1_i32 : i32 to index
      %46 = arith.index_cast %arg17 : i32 to index
      %47 = arith.index_cast %6 : i32 to index
      %48 = arith.index_cast %c1024_i32 : i32 to index
      %49 = arith.index_cast %arg14 : i32 to index
      %50 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6] -> ((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s6) * ((-s1 + s2 + s3 - 1) floordiv s3))>()[%42, %43, %44, %45, %46, %47, %49]
      %51 = arith.index_cast %50 : index to i64
      %52 = arith.divsi %arg18, %c2_i32 : i32
      %53 = arith.index_cast %52 : i32 to index
      %54 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%36, %53]
      %reinterpret_cast_15 = memref.reinterpret_cast %arg9 to offset: [%54], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %55 = memref.load %reinterpret_cast_15[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %56 = arith.muli %55, %c128_i32 : i32
      %57 = arith.remsi %arg18, %c2_i32 : i32
      %58 = arith.muli %57, %c64_i32 : i32
      %59 = arith.addi %56, %58 : i32
      %60 = arith.index_cast %59 : i32 to index
      %61 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 64)>()[%24, %22, %60]
      %reinterpret_cast_16 = memref.reinterpret_cast %arg4 to offset: [%61], sizes: [64, 64], strides: [64, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
      %62 = hivm.hir.pointer_cast(%c8192_i64) : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
      %cast_17 = memref.cast %62 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
      %63 = affine.max affine_map<()[s0] -> (2048, s0)>()[%60]
      %64 = affine.min affine_map<()[s0, s1] -> (s1 + 64, s0)>()[%63, %60]
      %65 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%64, %60]
      %66 = arith.cmpi slt, %65, %c64 : index
      %subview_18 = memref.subview %reinterpret_cast_16[0, 0] [%65, 64] [1, 1] : memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
      %67 = affine.apply affine_map<()[s0, s1] -> ((s0 - s1 + 15) floordiv 16)>()[%64, %60]
      %subview_19 = memref.subview %62[0, 0, 0, 0] [4, %67, 16, 16] [1, 1, 1, 1] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>>
      %cast_20 = memref.cast %subview_19 : memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
      scf.if %66 {
        hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
        %collapse_shape = memref.collapse_shape %62 [[0, 1, 2, 3]] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> into memref<4096xf16, #hivm.address_space<cbuf>>
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<4096xf16, #hivm.address_space<cbuf>>)
        hivm.hir.pipe_barrier[<PIPE_MTE2>]
      } {hivm.unlikely_condition}
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
      hivm.hir.nd2nz {dst_continuous} ins(%subview_18 : memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_20 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      %reinterpret_cast_21 = memref.reinterpret_cast %arg5 to offset: [%61], sizes: [64, 64], strides: [64, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
      %68 = hivm.hir.pointer_cast(%c16384_i64) : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
      %cast_22 = memref.cast %68 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
      %subview_23 = memref.subview %reinterpret_cast_21[0, 0] [%65, 64] [1, 1] : memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
      %subview_24 = memref.subview %68[0, 0, 0, 0] [4, %67, 16, 16] [1, 1, 1, 1] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>>
      %cast_25 = memref.cast %subview_24 : memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
      scf.if %66 {
        hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
        %collapse_shape = memref.collapse_shape %68 [[0, 1, 2, 3]] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> into memref<4096xf16, #hivm.address_space<cbuf>>
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<4096xf16, #hivm.address_space<cbuf>>)
        hivm.hir.pipe_barrier[<PIPE_MTE2>]
      } {hivm.unlikely_condition}
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
      hivm.hir.nd2nz {dst_continuous} ins(%subview_23 : memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_25 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
      %69 = hivm.hir.pointer_cast(%c0_i64_5) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
      %cast_26 = memref.cast %69 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %c-1_i64 = arith.constant -1 : i64
      hivm.hir.mmadL1 {b_transpose, fixpipe_already_inserted = true} ins(%cast, %cast_17, %true, %33, %c64, %65 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c-1_i64, %c0_i64_4, %c-1_i64, %c2_i64_1, %51, %c-1_i64, %c-1_i64 : i64, i64, i64, i64, i64, i64, i64)
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%view : memref<64x64xf32, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      annotation.mark %view : memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 1
      %70 = hivm.hir.pointer_cast(%c24576_i64) : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
      %cast_27 = memref.cast %70 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
      hivm.hir.nd2nz {dst_continuous} ins(%view_6 : memref<64x64xf16, #hivm.address_space<gm>>) outs(%cast_27 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 3
      %71 = hivm.hir.pointer_cast(%c16384_i64) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
      %cast_28 = memref.cast %71 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
      %c-1_i64_29 = arith.constant -1 : i64
      hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_27, %cast_22, %true, %c64, %c64, %c64 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_28 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c0_i64_3, %c-1_i64_29, %c-1_i64_29, %c3_i64_0, %51, %c-1_i64_29, %c-1_i64_29 : i64, i64, i64, i64, i64, i64, i64)
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 4
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_28 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%view_7 : memref<64x64xf32, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
      annotation.mark %view_7 : memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0
    }
    %reinterpret_cast_14 = memref.reinterpret_cast %arg11 to offset: [%37], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %41 = memref.load %reinterpret_cast_14[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    scf.for %arg18 = %c0_i32 to %41 step %c1_i32  : i32 {
      %42 = arith.index_cast %arg18 : i32 to index
      %43 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%36, %42]
      %reinterpret_cast_15 = memref.reinterpret_cast %arg12 to offset: [%43], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %44 = memref.load %reinterpret_cast_15[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %45 = arith.muli %44, %c128_i32 : i32
      scf.for %arg19 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
        %46 = arith.index_cast %arg19 : i32 to index
        %47 = arith.index_cast %c0_i32 : i32 to index
        %48 = arith.index_cast %c2_i32 : i32 to index
        %49 = arith.index_cast %c1_i32 : i32 to index
        %50 = arith.index_cast %arg18 : i32 to index
        %51 = arith.index_cast %c0_i32 : i32 to index
        %52 = arith.index_cast %41 : i32 to index
        %53 = arith.index_cast %c1_i32 : i32 to index
        %54 = arith.index_cast %arg17 : i32 to index
        %55 = arith.index_cast %6 : i32 to index
        %56 = arith.index_cast %c1024_i32 : i32 to index
        %57 = arith.index_cast %arg14 : i32 to index
        %58 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10] -> ((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s7) * ((-s1 + s2 + s3 - 1) floordiv s3) + ((s8 - s9) floordiv s10) * (((-s1 + s2 + s3 - 1) floordiv s3) * ((-s5 + s6 + s7 - 1) floordiv s7)))>()[%46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %57]
        %59 = arith.index_cast %58 : index to i64
        %60 = arith.muli %arg19, %c64_i32 : i32
        %61 = arith.addi %45, %60 : i32
        %62 = arith.index_cast %61 : i32 to index
        %63 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 64)>()[%24, %22, %62]
        %reinterpret_cast_16 = memref.reinterpret_cast %arg4 to offset: [%63], sizes: [64, 64], strides: [64, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
        %64 = hivm.hir.pointer_cast(%c32768_i64) : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
        %cast_17 = memref.cast %64 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
        %65 = affine.max affine_map<()[s0] -> (2048, s0)>()[%62]
        %66 = affine.min affine_map<()[s0, s1] -> (s1 + 64, s0)>()[%65, %62]
        %67 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%66, %62]
        %68 = arith.cmpi slt, %67, %c64 : index
        %subview_18 = memref.subview %reinterpret_cast_16[0, 0] [%67, 64] [1, 1] : memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
        %69 = affine.apply affine_map<()[s0, s1] -> ((s0 - s1 + 15) floordiv 16)>()[%66, %62]
        %subview_19 = memref.subview %64[0, 0, 0, 0] [4, %69, 16, 16] [1, 1, 1, 1] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>>
        %cast_20 = memref.cast %subview_19 : memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
        scf.if %68 {
          hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
          %collapse_shape = memref.collapse_shape %64 [[0, 1, 2, 3]] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> into memref<4096xf16, #hivm.address_space<cbuf>>
          hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
          hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<4096xf16, #hivm.address_space<cbuf>>)
          hivm.hir.pipe_barrier[<PIPE_MTE2>]
        } {hivm.unlikely_condition}
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
        hivm.hir.nd2nz {dst_continuous} ins(%subview_18 : memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_20 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        %reinterpret_cast_21 = memref.reinterpret_cast %arg5 to offset: [%63], sizes: [64, 64], strides: [64, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
        %70 = hivm.hir.pointer_cast(%c40960_i64) : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
        %cast_22 = memref.cast %70 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
        %subview_23 = memref.subview %reinterpret_cast_21[0, 0] [%67, 64] [1, 1] : memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
        %subview_24 = memref.subview %70[0, 0, 0, 0] [4, %69, 16, 16] [1, 1, 1, 1] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>>
        %cast_25 = memref.cast %subview_24 : memref<4x?x16x16xf16, strided<[1024, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
        scf.if %68 {
          hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
          %collapse_shape = memref.collapse_shape %70 [[0, 1, 2, 3]] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> into memref<4096xf16, #hivm.address_space<cbuf>>
          hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
          hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<4096xf16, #hivm.address_space<cbuf>>)
          hivm.hir.pipe_barrier[<PIPE_MTE2>]
        } {hivm.unlikely_condition}
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
        hivm.hir.nd2nz {dst_continuous} ins(%subview_23 : memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_25 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
        %71 = hivm.hir.pointer_cast(%c32768_i64) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
        %cast_26 = memref.cast %71 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
        hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
        %c-1_i64 = arith.constant -1 : i64
        hivm.hir.mmadL1 {b_transpose, fixpipe_already_inserted = true} ins(%cast, %cast_17, %true, %33, %c64, %67 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c-1_i64, %c0_i64_2, %c-1_i64, %c2_i64, %59, %c-1_i64, %c-1_i64 : i64, i64, i64, i64, i64, i64, i64)
        hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 5
        hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%view_8 : memref<64x64xf32, #hivm.address_space<gm>>)
        hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
        annotation.mark %view_8 : memref<64x64xf32, #hivm.address_space<gm>>
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 1
        %72 = hivm.hir.pointer_cast(%c49152_i64) : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
        %cast_27 = memref.cast %72 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
        hivm.hir.nd2nz {dst_continuous} ins(%view_9 : memref<64x64xf16, #hivm.address_space<gm>>) outs(%cast_27 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>) init_out_buffer = false
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 6
        %73 = hivm.hir.pointer_cast(%c49152_i64) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
        %cast_28 = memref.cast %73 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
        hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
        %c-1_i64_29 = arith.constant -1 : i64
        hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_27, %cast_22, %true, %c64, %c64, %c64 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_28 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c0_i64, %c-1_i64_29, %c-1_i64_29, %c3_i64, %59, %c-1_i64_29, %c-1_i64_29 : i64, i64, i64, i64, i64, i64, i64)
        hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 7
        hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_28 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%view_10 : memref<64x64xf32, #hivm.address_space<gm>>)
        hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
        annotation.mark %view_10 : memref<64x64xf32, #hivm.address_space<gm>>
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0
      }
    }
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
  }
  hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 4
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 5
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 7
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}

func.func @triton_flex_attention_fwd_mask_out_2_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg10: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg11: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg12: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg13: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg14: i32, %arg15: i32, %arg16: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false]> : vector<17xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c86272_i64 = arith.constant 86272 : i64
  %c119840_i64 = arith.constant 119840 : i64
  %c86016_i64 = arith.constant 86016 : i64
  %c69632_i64 = arith.constant 69632 : i64
  %c53248_i64 = arith.constant 53248 : i64
  %c36864_i64 = arith.constant 36864 : i64
  %c136992_i64 = arith.constant 136992 : i64
  %c120608_i64 = arith.constant 120608 : i64
  %c120352_i64 = arith.constant 120352 : i64
  %c120096_i64 = arith.constant 120096 : i64
  %c120064_i64 = arith.constant 120064 : i64
  %c20480_i64 = arith.constant 20480 : i64
  %c128000_i64 = arith.constant 128000 : i64
  %c119808_i64 = arith.constant 119808 : i64
  %c16384_i64 = arith.constant 16384 : i64
  %c0_i64 = arith.constant 0 : i64
  %c119552_i64 = arith.constant 119552 : i64
  %c144640_i64 = arith.constant 144640 : i64
  %c144384_i64 = arith.constant 144384 : i64
  %c119296_i64 = arith.constant 119296 : i64
  %c102912_i64 = arith.constant 102912 : i64
  %c102656_i64 = arith.constant 102656 : i64
  %cst = arith.constant 0xFF800000 : f32
  %c16_i32 = arith.constant 16 : i32
  %c1048576_i32 = arith.constant 1048576 : i32
  %c131072_i32 = arith.constant 131072 : i32
  %c64_i32 = arith.constant 64 : i32
  %c8_i32 = arith.constant 8 : i32
  %c2048_i32 = arith.constant 2048 : i32
  %c32_i32 = arith.constant 32 : i32
  %c2_i32 = arith.constant 2 : i32
  %cst_0 = arith.constant 0.000000e+00 : f32
  %c128_i32 = arith.constant 128 : i32
  %cst_1 = arith.constant 1.250000e-01 : f32
  %c16384_i32 = arith.constant 16384 : i32
  %c0_i32 = arith.constant 0 : i32
  %cst_2 = arith.constant 1.000000e+00 : f32
  %c1024_i32 = arith.constant 1024 : i32
  %c0 = arith.constant 0 : index
  %c1_i32 = arith.constant 1 : i32
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg14, %arg15 : i32
  %1 = arith.muli %0, %arg16 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg16, %arg15 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg14 : i32
  %7 = hivm.hir.pointer_cast(%c102656_i64) : memref<64xf32, #hivm.address_space<ub>>
  hivm.hir.vbrc ins(%cst : f32) outs(%7 : memref<64xf32, #hivm.address_space<ub>>)
  %8 = hivm.hir.pointer_cast(%c102912_i64) : memref<64x64xf32, #hivm.address_space<ub>>
  %collapse_shape = memref.collapse_shape %8 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
  hivm.hir.vbrc ins(%cst_0 : f32) outs(%collapse_shape : memref<4096xf32, #hivm.address_space<ub>>)
  %9 = hivm.hir.pointer_cast(%c119296_i64) : memref<64xf32, #hivm.address_space<ub>>
  hivm.hir.vbrc ins(%cst_0 : f32) outs(%9 : memref<64xf32, #hivm.address_space<ub>>)
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 2
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 4
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 5
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 7
  %10 = arith.index_cast %2 : i64 to index
  %11 = affine.apply affine_map<()[s0] -> (s0 * 81920)>()[%10]
  %view = memref.view %arg2[%11][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  %12 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 16384)>()[%10]
  %view_3 = memref.view %arg2[%12][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf16, #hivm.address_space<gm>>
  %13 = hivm.hir.get_sub_block_idx -> i64
  %14 = arith.index_cast %13 : i64 to index
  %15 = arith.cmpi eq, %14, %c0 : index
  %16 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 24576)>()[%10]
  %view_4 = memref.view %arg2[%16][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  %17 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 40960)>()[%10]
  %view_5 = memref.view %arg2[%17][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  %18 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 57344)>()[%10]
  %view_6 = memref.view %arg2[%18][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf16, #hivm.address_space<gm>>
  %19 = affine.apply affine_map<()[s0] -> (s0 * 81920 + 65536)>()[%10]
  %view_7 = memref.view %arg2[%19][] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
  hivm.hir.pipe_barrier[<PIPE_V>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  scf.for %arg17 = %6 to %c1024_i32 step %arg14  : i32 {
    %20 = arith.remsi %arg17, %c32_i32 : i32
    %21 = arith.divsi %arg17, %c32_i32 : i32
    %22 = arith.divsi %21, %c8_i32 : i32
    %23 = arith.remsi %21, %c8_i32 : i32
    %24 = arith.muli %22, %c1048576_i32 : i32
    %25 = arith.index_cast %24 : i32 to index
    %26 = arith.muli %23, %c131072_i32 : i32
    %27 = arith.index_cast %26 : i32 to index
    %28 = arith.muli %20, %c64_i32 : i32
    %29 = arith.divsi %20, %c2_i32 : i32
    %30 = arith.muli %29, %c16_i32 : i32
    %31 = arith.index_cast %28 : i32 to index
    %32 = affine.max affine_map<()[s0] -> (2048, s0)>()[%31]
    %33 = affine.min affine_map<()[s0, s1] -> (s1 + 64, s0)>()[%32, %31]
    %34 = arith.index_cast %30 : i32 to index
    %35 = arith.index_cast %29 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [%35], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %36 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %37 = arith.muli %36, %c2_i32 : i32
    %38 = arith.minsi %37, %c32_i32 : i32
    %39 = arith.muli %29, %c128_i32 : i32
    %reinterpret_cast_8 = memref.reinterpret_cast %arg7 to offset: [%35], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %40 = arith.index_cast %39 : i32 to index
    %41 = hivm.hir.pointer_cast(%c144384_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.copy ins(%9 : memref<64xf32, #hivm.address_space<ub>>) outs(%41 : memref<64xf32, #hivm.address_space<ub>>)
    %42 = hivm.hir.pointer_cast(%c144640_i64) : memref<64x64xf32, #hivm.address_space<ub>>
    %collapse_shape_9 = memref.collapse_shape %42 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
    hivm.hir.copy ins(%collapse_shape : memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_9 : memref<4096xf32, #hivm.address_space<ub>>)
    %43 = hivm.hir.pointer_cast(%c119552_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.copy ins(%7 : memref<64xf32, #hivm.address_space<ub>>) outs(%43 : memref<64xf32, #hivm.address_space<ub>>)
    %44:3 = scf.for %arg18 = %c0_i32 to %38 step %c1_i32 iter_args(%arg19 = %41, %arg20 = %42, %arg21 = %43) -> (memref<64xf32, #hivm.address_space<ub>>, memref<64x64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>)  : i32 {
      %63 = arith.divsi %arg18, %c2_i32 : i32
      %64 = arith.index_cast %63 : i32 to index
      %65 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%34, %64]
      %reinterpret_cast_16 = memref.reinterpret_cast %arg9 to offset: [%65], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %66 = memref.load %reinterpret_cast_16[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %67 = arith.muli %66, %c128_i32 : i32
      %68 = arith.remsi %arg18, %c2_i32 : i32
      %69 = arith.muli %68, %c64_i32 : i32
      %70 = arith.addi %67, %69 : i32
      %71 = arith.index_cast %70 : i32 to index
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 0
      %72 = hivm.hir.pointer_cast(%c0_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %collapse_shape_17 = memref.collapse_shape %view [[0, 1]] : memref<64x64xf32, #hivm.address_space<gm>> into memref<4096xf32, #hivm.address_space<gm>>
      %collapse_shape_18 = memref.collapse_shape %72 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.load ins(%collapse_shape_17 : memref<4096xf32, #hivm.address_space<gm>>) outs(%collapse_shape_18 : memref<4096xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 2
      %73 = hivm.hir.pointer_cast(%c0_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %collapse_shape_19 = memref.collapse_shape %73 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vmul ins(%collapse_shape_18, %cst_1 : memref<4096xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_19 : memref<4096xf32, #hivm.address_space<ub>>)
      %74 = memref.load %reinterpret_cast_16[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %75 = arith.muli %74, %c128_i32 : i32
      %76 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %77 = arith.addi %76, %63 : i32
      %78 = arith.muli %77, %c16384_i32 : i32
      %79 = arith.index_cast %78 : i32 to index
      %80 = arith.index_cast %75 : i32 to index
      %81 = affine.apply affine_map<()[s0, s1, s2, s3, s4] -> (s0 + s1 + s2 * 128 - s3 * 128 - s4)>()[%71, %79, %31, %40, %80]
      %reinterpret_cast_20 = memref.reinterpret_cast %arg6 to offset: [%81], sizes: [64, 64], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<64x64xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %82 = hivm.hir.pointer_cast(%c16384_i64) : memref<64x64xi8, #hivm.address_space<ub>>
      hivm.hir.load ins(%reinterpret_cast_20 : memref<64x64xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>) outs(%82 : memref<64x64xi8, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      %83 = hivm.hir.pointer_cast(%c119808_i64) : memref<64x64xf16, #hivm.address_space<ub>>
      %collapse_shape_21 = memref.collapse_shape %82 [[0, 1]] : memref<64x64xi8, #hivm.address_space<ub>> into memref<4096xi8, #hivm.address_space<ub>>
      %collapse_shape_22 = memref.collapse_shape %83 [[0, 1]] : memref<64x64xf16, #hivm.address_space<ub>> into memref<4096xf16, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vcast ins(%collapse_shape_21 : memref<4096xi8, #hivm.address_space<ub>>) outs(%collapse_shape_22 : memref<4096xf16, #hivm.address_space<ub>>)
      %84 = hivm.hir.pointer_cast(%c128000_i64) : memref<64x64xi32, #hivm.address_space<ub>>
      %collapse_shape_23 = memref.collapse_shape %84 [[0, 1]] : memref<64x64xi32, #hivm.address_space<ub>> into memref<4096xi32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vcast ins(%collapse_shape_22 : memref<4096xf16, #hivm.address_space<ub>>) outs(%collapse_shape_23 : memref<4096xi32, #hivm.address_space<ub>>) round_mode = <trunc>
      %85 = hivm.hir.pointer_cast(%c128000_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %collapse_shape_24 = memref.collapse_shape %85 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vcast ins(%collapse_shape_23 : memref<4096xi32, #hivm.address_space<ub>>) outs(%collapse_shape_24 : memref<4096xf32, #hivm.address_space<ub>>)
      %86 = hivm.hir.pointer_cast(%c128000_i64) : memref<64x64xi1, #hivm.address_space<ub>>
      %collapse_shape_25 = memref.collapse_shape %86 [[0, 1]] : memref<64x64xi1, #hivm.address_space<ub>> into memref<4096xi1, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vcmp ins(%collapse_shape_24, %cst_0 : memref<4096xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_25 : memref<4096xi1, #hivm.address_space<ub>>)
      %87 = hivm.hir.pointer_cast(%c128000_i64) : memref<64x64xi1, #hivm.address_space<ub>>
      %collapse_shape_26 = memref.collapse_shape %87 [[0, 1]] : memref<64x64xi1, #hivm.address_space<ub>> into memref<4096xi1, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vnot ins(%collapse_shape_25 : memref<4096xi1, #hivm.address_space<ub>>) outs(%collapse_shape_26 : memref<4096xi1, #hivm.address_space<ub>>)
      %88 = hivm.hir.pointer_cast(%c20480_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %collapse_shape_27 = memref.collapse_shape %88 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      %89 = hivm.hir.pointer_cast(%c119808_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsel ins(%collapse_shape_26, %collapse_shape_19, %cst : memref<4096xi1, #hivm.address_space<ub>>, memref<4096xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_27 : memref<4096xf32, #hivm.address_space<ub>>) temp_buffer(%89 : memref<16xf32, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      %90 = hivm.hir.pointer_cast(%c119808_i64) : memref<64x1xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vreduce <max> ins(%88 : memref<64x64xf32, #hivm.address_space<ub>>) outs(%90 : memref<64x1xf32, #hivm.address_space<ub>>) reduce_dims = [1]
      %collapse_shape_28 = memref.collapse_shape %90 [[0, 1]] : memref<64x1xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
      %91 = hivm.hir.pointer_cast(%c119808_i64) : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vmax ins(%arg21, %collapse_shape_28 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%91 : memref<64xf32, #hivm.address_space<ub>>)
      %92 = hivm.hir.pointer_cast(%c120064_i64) : memref<64xi1, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vcmp ins(%91, %7 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%92 : memref<64xi1, #hivm.address_space<ub>>)
      %93 = hivm.hir.pointer_cast(%c120096_i64) : memref<64xf32, #hivm.address_space<ub>>
      %94 = hivm.hir.pointer_cast(%c120352_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsel ins(%92, %cst_0, %91 : memref<64xi1, #hivm.address_space<ub>>, f32, memref<64xf32, #hivm.address_space<ub>>) outs(%93 : memref<64xf32, #hivm.address_space<ub>>) temp_buffer(%94 : memref<16xf32, #hivm.address_space<ub>>)
      %95 = hivm.hir.pointer_cast(%c120352_i64) : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsub ins(%arg21, %93 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%95 : memref<64xf32, #hivm.address_space<ub>>)
      %96 = hivm.hir.pointer_cast(%c120352_i64) : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%95 : memref<64xf32, #hivm.address_space<ub>>) outs(%96 : memref<64xf32, #hivm.address_space<ub>>)
      %expand_shape_29 = memref.expand_shape %93 [[0, 1]] output_shape [64, 1] : memref<64xf32, #hivm.address_space<ub>> into memref<64x1xf32, #hivm.address_space<ub>>
      %97 = hivm.hir.pointer_cast(%c20480_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %98 = hivm.hir.pointer_cast(%c120608_i64) : memref<512xf32, #hivm.address_space<ub>>
      hivm.hir.vsub ins(%88, %expand_shape_29 : memref<64x64xf32, #hivm.address_space<ub>>, memref<64x1xf32, #hivm.address_space<ub>>) outs(%97 : memref<64x64xf32, #hivm.address_space<ub>>) temp_buffer(%98 : memref<512xf32, #hivm.address_space<ub>>) broadcast = [1]
      %99 = hivm.hir.pointer_cast(%c20480_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %collapse_shape_30 = memref.collapse_shape %97 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      %collapse_shape_31 = memref.collapse_shape %99 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%collapse_shape_30 : memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_31 : memref<4096xf32, #hivm.address_space<ub>>)
      %100 = hivm.hir.pointer_cast(%c120064_i64) : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.vmul ins(%arg19, %96 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%100 : memref<64xf32, #hivm.address_space<ub>>)
      %101 = hivm.hir.pointer_cast(%c120608_i64) : memref<64x1xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vreduce <sum> ins(%99 : memref<64x64xf32, #hivm.address_space<ub>>) outs(%101 : memref<64x1xf32, #hivm.address_space<ub>>) reduce_dims = [1]
      %collapse_shape_32 = memref.collapse_shape %101 [[0, 1]] : memref<64x1xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
      %102 = hivm.hir.pointer_cast(%c144384_i64) : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vadd ins(%100, %collapse_shape_32 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%102 : memref<64xf32, #hivm.address_space<ub>>)
      %expand_shape_33 = memref.expand_shape %96 [[0, 1]] output_shape [64, 1] : memref<64xf32, #hivm.address_space<ub>> into memref<64x1xf32, #hivm.address_space<ub>>
      %103 = hivm.hir.pointer_cast(%c120608_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %104 = hivm.hir.pointer_cast(%c136992_i64) : memref<512xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vmul ins(%arg20, %expand_shape_33 : memref<64x64xf32, #hivm.address_space<ub>>, memref<64x1xf32, #hivm.address_space<ub>>) outs(%103 : memref<64x64xf32, #hivm.address_space<ub>>) temp_buffer(%104 : memref<512xf32, #hivm.address_space<ub>>) broadcast = [1]
      %105 = hivm.hir.pointer_cast(%c20480_i64) : memref<64x64xf16, #hivm.address_space<ub>>
      %collapse_shape_34 = memref.collapse_shape %105 [[0, 1]] : memref<64x64xf16, #hivm.address_space<ub>> into memref<4096xf16, #hivm.address_space<ub>>
      hivm.hir.vcast ins(%collapse_shape_31 : memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_34 : memref<4096xf16, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 3
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      scf.if %15 {
        %collapse_shape_39 = memref.collapse_shape %view_3 [[0, 1]] : memref<64x64xf16, #hivm.address_space<gm>> into memref<4096xf16, #hivm.address_space<gm>>
        hivm.hir.store ins(%collapse_shape_34 : memref<4096xf16, #hivm.address_space<ub>>) outs(%collapse_shape_39 : memref<4096xf16, #hivm.address_space<gm>>)
      }
      hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
      annotation.mark %view_3 : memref<64x64xf16, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_S>] flag = 1
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 0
      %106 = hivm.hir.pointer_cast(%c36864_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %collapse_shape_35 = memref.collapse_shape %view_4 [[0, 1]] : memref<64x64xf32, #hivm.address_space<gm>> into memref<4096xf32, #hivm.address_space<gm>>
      %collapse_shape_36 = memref.collapse_shape %106 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
      hivm.hir.load ins(%collapse_shape_35 : memref<4096xf32, #hivm.address_space<gm>>) outs(%collapse_shape_36 : memref<4096xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 4
      %107 = hivm.hir.pointer_cast(%c144640_i64) : memref<64x64xf32, #hivm.address_space<ub>>
      %collapse_shape_37 = memref.collapse_shape %103 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      %collapse_shape_38 = memref.collapse_shape %107 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vadd ins(%collapse_shape_36, %collapse_shape_37 : memref<4096xf32, #hivm.address_space<ub>>, memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_38 : memref<4096xf32, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
      hivm.hir.copy ins(%91 : memref<64xf32, #hivm.address_space<ub>>) outs(%arg21 : memref<64xf32, #hivm.address_space<ub>>)
      scf.yield %102, %107, %arg21 : memref<64xf32, #hivm.address_space<ub>>, memref<64x64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>
    }
    %reinterpret_cast_10 = memref.reinterpret_cast %arg11 to offset: [%35], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %45 = memref.load %reinterpret_cast_10[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %46:3 = scf.for %arg18 = %c0_i32 to %45 step %c1_i32 iter_args(%arg19 = %44#0, %arg20 = %44#1, %arg21 = %44#2) -> (memref<64xf32, #hivm.address_space<ub>>, memref<64x64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>)  : i32 {
      %63:3 = scf.for %arg22 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg23 = %arg19, %arg24 = %arg20, %arg25 = %arg21) -> (memref<64xf32, #hivm.address_space<ub>>, memref<64x64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>)  : i32 {
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 0
        %64 = hivm.hir.pointer_cast(%c53248_i64) : memref<64x64xf32, #hivm.address_space<ub>>
        %collapse_shape_16 = memref.collapse_shape %view_5 [[0, 1]] : memref<64x64xf32, #hivm.address_space<gm>> into memref<4096xf32, #hivm.address_space<gm>>
        %collapse_shape_17 = memref.collapse_shape %64 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.load ins(%collapse_shape_16 : memref<4096xf32, #hivm.address_space<gm>>) outs(%collapse_shape_17 : memref<4096xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 5
        %65 = hivm.hir.pointer_cast(%c53248_i64) : memref<64x64xf32, #hivm.address_space<ub>>
        %collapse_shape_18 = memref.collapse_shape %65 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.vmul ins(%collapse_shape_17, %cst_1 : memref<4096xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_18 : memref<4096xf32, #hivm.address_space<ub>>)
        %66 = hivm.hir.pointer_cast(%c119808_i64) : memref<64x1xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vreduce <max> ins(%65 : memref<64x64xf32, #hivm.address_space<ub>>) outs(%66 : memref<64x1xf32, #hivm.address_space<ub>>) reduce_dims = [1]
        %collapse_shape_19 = memref.collapse_shape %66 [[0, 1]] : memref<64x1xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
        %67 = hivm.hir.pointer_cast(%c119808_i64) : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vmax ins(%arg25, %collapse_shape_19 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%67 : memref<64xf32, #hivm.address_space<ub>>)
        %68 = hivm.hir.pointer_cast(%c120064_i64) : memref<64xi1, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vcmp ins(%67, %7 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%68 : memref<64xi1, #hivm.address_space<ub>>)
        %69 = hivm.hir.pointer_cast(%c120096_i64) : memref<64xf32, #hivm.address_space<ub>>
        %70 = hivm.hir.pointer_cast(%c120352_i64) : memref<16xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vsel ins(%68, %cst_0, %67 : memref<64xi1, #hivm.address_space<ub>>, f32, memref<64xf32, #hivm.address_space<ub>>) outs(%69 : memref<64xf32, #hivm.address_space<ub>>) temp_buffer(%70 : memref<16xf32, #hivm.address_space<ub>>)
        %71 = hivm.hir.pointer_cast(%c120352_i64) : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vsub ins(%arg25, %69 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%71 : memref<64xf32, #hivm.address_space<ub>>)
        %72 = hivm.hir.pointer_cast(%c120352_i64) : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vexp ins(%71 : memref<64xf32, #hivm.address_space<ub>>) outs(%72 : memref<64xf32, #hivm.address_space<ub>>)
        %expand_shape_20 = memref.expand_shape %69 [[0, 1]] output_shape [64, 1] : memref<64xf32, #hivm.address_space<ub>> into memref<64x1xf32, #hivm.address_space<ub>>
        %73 = hivm.hir.pointer_cast(%c53248_i64) : memref<64x64xf32, #hivm.address_space<ub>>
        %74 = hivm.hir.pointer_cast(%c120608_i64) : memref<512xf32, #hivm.address_space<ub>>
        hivm.hir.vsub ins(%65, %expand_shape_20 : memref<64x64xf32, #hivm.address_space<ub>>, memref<64x1xf32, #hivm.address_space<ub>>) outs(%73 : memref<64x64xf32, #hivm.address_space<ub>>) temp_buffer(%74 : memref<512xf32, #hivm.address_space<ub>>) broadcast = [1]
        %75 = hivm.hir.pointer_cast(%c53248_i64) : memref<64x64xf32, #hivm.address_space<ub>>
        %collapse_shape_21 = memref.collapse_shape %73 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        %collapse_shape_22 = memref.collapse_shape %75 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vexp ins(%collapse_shape_21 : memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_22 : memref<4096xf32, #hivm.address_space<ub>>)
        %76 = hivm.hir.pointer_cast(%c120064_i64) : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.vmul ins(%arg23, %72 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%76 : memref<64xf32, #hivm.address_space<ub>>)
        %77 = hivm.hir.pointer_cast(%c120608_i64) : memref<64x1xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vreduce <sum> ins(%75 : memref<64x64xf32, #hivm.address_space<ub>>) outs(%77 : memref<64x1xf32, #hivm.address_space<ub>>) reduce_dims = [1]
        %collapse_shape_23 = memref.collapse_shape %77 [[0, 1]] : memref<64x1xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
        %78 = hivm.hir.pointer_cast(%c144384_i64) : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vadd ins(%76, %collapse_shape_23 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%78 : memref<64xf32, #hivm.address_space<ub>>)
        %expand_shape_24 = memref.expand_shape %72 [[0, 1]] output_shape [64, 1] : memref<64xf32, #hivm.address_space<ub>> into memref<64x1xf32, #hivm.address_space<ub>>
        %79 = hivm.hir.pointer_cast(%c120608_i64) : memref<64x64xf32, #hivm.address_space<ub>>
        %80 = hivm.hir.pointer_cast(%c136992_i64) : memref<512xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vmul ins(%arg24, %expand_shape_24 : memref<64x64xf32, #hivm.address_space<ub>>, memref<64x1xf32, #hivm.address_space<ub>>) outs(%79 : memref<64x64xf32, #hivm.address_space<ub>>) temp_buffer(%80 : memref<512xf32, #hivm.address_space<ub>>) broadcast = [1]
        %81 = hivm.hir.pointer_cast(%c53248_i64) : memref<64x64xf16, #hivm.address_space<ub>>
        %collapse_shape_25 = memref.collapse_shape %81 [[0, 1]] : memref<64x64xf16, #hivm.address_space<ub>> into memref<4096xf16, #hivm.address_space<ub>>
        hivm.hir.vcast ins(%collapse_shape_22 : memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_25 : memref<4096xf16, #hivm.address_space<ub>>)
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 6
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        scf.if %15 {
          %collapse_shape_30 = memref.collapse_shape %view_6 [[0, 1]] : memref<64x64xf16, #hivm.address_space<gm>> into memref<4096xf16, #hivm.address_space<gm>>
          hivm.hir.store ins(%collapse_shape_25 : memref<4096xf16, #hivm.address_space<ub>>) outs(%collapse_shape_30 : memref<4096xf16, #hivm.address_space<gm>>)
        }
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
        annotation.mark %view_6 : memref<64x64xf16, #hivm.address_space<gm>>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_S>] flag = 1
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 0
        %82 = hivm.hir.pointer_cast(%c69632_i64) : memref<64x64xf32, #hivm.address_space<ub>>
        %collapse_shape_26 = memref.collapse_shape %view_7 [[0, 1]] : memref<64x64xf32, #hivm.address_space<gm>> into memref<4096xf32, #hivm.address_space<gm>>
        %collapse_shape_27 = memref.collapse_shape %82 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
        hivm.hir.load ins(%collapse_shape_26 : memref<4096xf32, #hivm.address_space<gm>>) outs(%collapse_shape_27 : memref<4096xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 7
        %83 = hivm.hir.pointer_cast(%c144640_i64) : memref<64x64xf32, #hivm.address_space<ub>>
        %collapse_shape_28 = memref.collapse_shape %79 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        %collapse_shape_29 = memref.collapse_shape %83 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vadd ins(%collapse_shape_27, %collapse_shape_28 : memref<4096xf32, #hivm.address_space<ub>>, memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_29 : memref<4096xf32, #hivm.address_space<ub>>)
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
        hivm.hir.copy ins(%67 : memref<64xf32, #hivm.address_space<ub>>) outs(%arg25 : memref<64xf32, #hivm.address_space<ub>>)
        scf.yield %78, %83, %arg25 : memref<64xf32, #hivm.address_space<ub>>, memref<64x64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>
      }
      scf.yield %63#0, %63#1, %63#2 : memref<64xf32, #hivm.address_space<ub>>, memref<64x64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>
    }
    %47 = hivm.hir.pointer_cast(%c119808_i64) : memref<64xi1, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vcmp ins(%46#0, %9 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%47 : memref<64xi1, #hivm.address_space<ub>>)
    %48 = hivm.hir.pointer_cast(%c86016_i64) : memref<64xf32, #hivm.address_space<ub>>
    %49 = hivm.hir.pointer_cast(%c119840_i64) : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vsel ins(%47, %cst_2, %46#0 : memref<64xi1, #hivm.address_space<ub>>, f32, memref<64xf32, #hivm.address_space<ub>>) outs(%48 : memref<64xf32, #hivm.address_space<ub>>) temp_buffer(%49 : memref<16xf32, #hivm.address_space<ub>>)
    %expand_shape = memref.expand_shape %48 [[0, 1]] output_shape [64, 1] : memref<64xf32, #hivm.address_space<ub>> into memref<64x1xf32, #hivm.address_space<ub>>
    %50 = hivm.hir.pointer_cast(%c86272_i64) : memref<64x64xf32, #hivm.address_space<ub>>
    %51 = hivm.hir.pointer_cast(%c119808_i64) : memref<512xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vdiv ins(%46#1, %expand_shape : memref<64x64xf32, #hivm.address_space<ub>>, memref<64x1xf32, #hivm.address_space<ub>>) outs(%50 : memref<64x64xf32, #hivm.address_space<ub>>) temp_buffer(%51 : memref<512xf32, #hivm.address_space<ub>>) broadcast = [1]
    %52 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 64)>()[%25, %27, %31]
    %reinterpret_cast_11 = memref.reinterpret_cast %arg13 to offset: [%52], sizes: [64, 64], strides: [64, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
    %53 = hivm.hir.pointer_cast(%c86272_i64) : memref<64x64xf16, #hivm.address_space<ub>>
    %collapse_shape_12 = memref.collapse_shape %50 [[0, 1]] : memref<64x64xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
    %collapse_shape_13 = memref.collapse_shape %53 [[0, 1]] : memref<64x64xf16, #hivm.address_space<ub>> into memref<4096xf16, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vcast ins(%collapse_shape_12 : memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_13 : memref<4096xf16, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    %54 = affine.min affine_map<()[s0, s1] -> (64, s0 - s1)>()[%33, %31]
    %55 = affine.max affine_map<()[s0] -> (0, s0)>()[%54]
    %subview = memref.subview %53[0, 0] [%55, 64] [1, 1] : memref<64x64xf16, #hivm.address_space<ub>> to memref<?x64xf16, strided<[64, 1]>, #hivm.address_space<ub>>
    %subview_14 = memref.subview %reinterpret_cast_11[0, 0] [%55, 64] [1, 1] : memref<64x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    scf.if %15 {
      %collapse_shape_16 = memref.collapse_shape %subview [[0, 1]] : memref<?x64xf16, strided<[64, 1]>, #hivm.address_space<ub>> into memref<?xf16, strided<[1]>, #hivm.address_space<ub>>
      %collapse_shape_17 = memref.collapse_shape %subview_14 [[0, 1]] : memref<?x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<gm>> into memref<?xf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
      hivm.hir.store ins(%collapse_shape_16 : memref<?xf16, strided<[1]>, #hivm.address_space<ub>>) outs(%collapse_shape_17 : memref<?xf16, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    } {limit_sub_block_id0}
    %56 = arith.muli %22, %c8_i32 : i32
    %57 = arith.addi %56, %23 : i32
    %58 = arith.muli %57, %c2048_i32 : i32
    %59 = arith.index_cast %58 : i32 to index
    %60 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%59, %31]
    %reinterpret_cast_15 = memref.reinterpret_cast %arg10 to offset: [%60], sizes: [64], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %61 = hivm.hir.pointer_cast(%c86016_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.vln ins(%48 : memref<64xf32, #hivm.address_space<ub>>) outs(%61 : memref<64xf32, #hivm.address_space<ub>>)
    %62 = hivm.hir.pointer_cast(%c86016_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vadd ins(%46#2, %61 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%62 : memref<64xf32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    scf.if %15 {
      hivm.hir.store ins(%62 : memref<64xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_15 : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    } {limit_sub_block_id0}
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
  }
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 3
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 6
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
}
