// -----// IR Dump After InjectSync (hivm-inject-sync) //----- //
func.func @sparse_flash_attention_prefill_kernel_cvpipe_mix_aic(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg5: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg6: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg8: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg10: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg11: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg12: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg13: i32 {tt.divisibility = 16 : i32}, %arg14: i32 {tt.divisibility = 16 : i32}, %arg15: i32 {tt.divisibility = 16 : i32}, %arg16: i32 {tt.divisibility = 16 : i32}, %arg17: i32 {tt.divisibility = 16 : i32}, %arg18: i32 {tt.divisibility = 16 : i32}, %arg19: i32 {tt.divisibility = 16 : i32}, %arg20: i32 {tt.divisibility = 16 : i32}, %arg21: i32 {tt.divisibility = 16 : i32}, %arg22: i32 {tt.divisibility = 16 : i32}, %arg23: i32 {tt.divisibility = 16 : i32}, %arg24: i32 {tt.divisibility = 16 : i32}, %arg25: i32 {tt.divisibility = 16 : i32}, %arg26: i32 {tt.divisibility = 16 : i32}, %arg27: i32 {tt.divisibility = 16 : i32}, %arg28: i32 {tt.divisibility = 16 : i32}, %arg29: i32 {tt.divisibility = 16 : i32}, %arg30: i32 {tt.divisibility = 16 : i32}, %arg31: i32 {tt.divisibility = 16 : i32}, %arg32: i32 {tt.divisibility = 16 : i32}, %arg33: i32 {tt.divisibility = 16 : i32}, %arg34: i32 {tt.divisibility = 16 : i32}, %arg35: i32 {tt.divisibility = 16 : i32}, %arg36: f32, %arg37: i32, %arg38: i32, %arg39: i32, %arg40: i32, %arg41: i32, %arg42: i32, %arg43: i32, %arg44: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false]> : vector<45xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c5_i64 = arith.constant 5 : i64
  %c3_i64 = arith.constant 3 : i64
  %c2_i64 = arith.constant 2 : i64
  %c1_i64 = arith.constant 1 : i64
  %c0_i64 = arith.constant 0 : i64
  %c1_i64_0 = arith.constant 1 : i64
  %c-1_i64 = arith.constant -1 : i64
  %c1_i64_1 = arith.constant 1 : i64
  %c-1_i64_2 = arith.constant -1 : i64
  %c1_i64_3 = arith.constant 1 : i64
  %c-1_i64_4 = arith.constant -1 : i64
  %c8192_i64 = arith.constant 8192 : i64
  %c405504_i64 = arith.constant 405504 : i64
  %c169984_i64 = arith.constant 169984 : i64
  %c401408_i64 = arith.constant 401408 : i64
  %c165888_i64 = arith.constant 165888 : i64
  %c385024_i64 = arith.constant 385024 : i64
  %c149504_i64 = arith.constant 149504 : i64
  %c382976_i64 = arith.constant 382976 : i64
  %c147456_i64 = arith.constant 147456 : i64
  %c251904_i64 = arith.constant 251904 : i64
  %c16384_i64 = arith.constant 16384 : i64
  %c235520_i64 = arith.constant 235520 : i64
  %c0_i64_5 = arith.constant 0 : i64
  %c128_i32 = arith.constant 128 : i32
  %c128 = arith.constant 128 : index
  %c256_i32 = arith.constant 256 : i32
  %c0_i32 = arith.constant 0 : i32
  %c8_i32 = arith.constant 8 : i32
  %c2_i32 = arith.constant 2 : i32
  %c512 = arith.constant 512 : index
  %true = arith.constant true
  %false = arith.constant false
  %c1_i32 = arith.constant 1 : i32
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg42, %arg43 : i32
  %1 = arith.muli %0, %arg44 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg44, %arg43 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg42 : i32
  %7 = arith.muli %6, %arg41 : i32
  %8 = arith.addi %6, %c1_i32 : i32
  %9 = arith.muli %8, %arg41 : i32
  %10 = arith.minsi %arg37, %9 : i32
  %11 = arith.muli %6, %arg32 : i32
  %12 = arith.muli %6, %arg34 : i32
  %13 = arith.index_cast %11 : i32 to index
  %14 = arith.index_cast %arg33 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg11 to offset: [%13], sizes: [16, 128], strides: [%14, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<16x128xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
  %15 = arith.index_cast %12 : i32 to index
  %16 = arith.index_cast %arg35 : i32 to index
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
  %17 = arith.index_cast %arg15 : i32 to index
  %18 = arith.index_cast %arg26 : i32 to index
  %19 = arith.index_cast %arg29 : i32 to index
  %20 = arith.index_cast %2 : i64 to index
  %21 = affine.apply affine_map<()[s0] -> (s0 * 8192)>()[%20]
  %view = memref.view %arg2[%21][] : memref<?xi8, #hivm.address_space<gm>> to memref<16x128xf32, #hivm.address_space<gm>>
  hivm.hir.set_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID1>]
  hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
  scf.for %arg45 = %7 to %10 step %c1_i32  : i32 {
    %22 = arith.muli %arg45, %arg13 : i32
    %23 = arith.muli %arg45, %arg24 : i32
    %24 = arith.muli %arg45, %arg27 : i32
    %25 = arith.index_cast %22 : i32 to index
    %reinterpret_cast_6 = memref.reinterpret_cast %arg3 to offset: [%25], sizes: [16, 512], strides: [%17, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<16x512xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %26 = affine.apply affine_map<()[s0] -> (s0 + 512)>()[%25]
    %reinterpret_cast_7 = memref.reinterpret_cast %arg3 to offset: [%26], sizes: [16, 64], strides: [%17, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<16x64xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %27 = arith.index_cast %23 : i32 to index
    %28 = arith.index_cast %24 : i32 to index
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID4>]
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID5>]
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID6>]
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID7>]
    scf.for %arg46 = %c0_i32 to %c8_i32 step %c1_i32  : i32 {
      %29 = arith.index_cast %arg46 : i32 to index
      %30 = arith.index_cast %c0_i32 : i32 to index
      %31 = arith.index_cast %c8_i32 : i32 to index
      %32 = arith.index_cast %c1_i32 : i32 to index
      %33 = arith.index_cast %arg45 : i32 to index
      %34 = arith.index_cast %7 : i32 to index
      %35 = arith.index_cast %10 : i32 to index
      %36 = arith.index_cast %c1_i32 : i32 to index
      %37 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6] -> (((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s6) * ((-s1 + s2 + s3 - 1) floordiv s3)) mod 2)>()[%29, %30, %31, %32, %33, %34, %36]
      %38 = arith.index_cast %37 : index to i1
      %c6_i64 = arith.constant 6 : i64
      %c7_i64 = arith.constant 7 : i64
      %39 = arith.select %38, %c6_i64, %c7_i64 : i64
      %c4_i64 = arith.constant 4 : i64
      %c5_i64_8 = arith.constant 5 : i64
      %40 = arith.select %38, %c4_i64, %c5_i64_8 : i64
      %c2_i64_9 = arith.constant 2 : i64
      %c3_i64_10 = arith.constant 3 : i64
      %41 = arith.select %38, %c2_i64_9, %c3_i64_10 : i64
      %c0_i64_11 = arith.constant 0 : i64
      %c1_i64_12 = arith.constant 1 : i64
      %42 = arith.select %38, %c0_i64_11, %c1_i64_12 : i64
      %43 = arith.index_cast %arg46 : i32 to index
      %44 = arith.index_cast %c0_i32 : i32 to index
      %45 = arith.index_cast %c8_i32 : i32 to index
      %46 = arith.index_cast %c1_i32 : i32 to index
      %47 = arith.index_cast %arg45 : i32 to index
      %48 = arith.index_cast %7 : i32 to index
      %49 = arith.index_cast %10 : i32 to index
      %50 = arith.index_cast %c1_i32 : i32 to index
      %51 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6] -> ((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s6) * ((-s1 + s2 + s3 - 1) floordiv s3))>()[%43, %44, %45, %46, %47, %48, %50]
      %52 = arith.index_cast %51 : index to i64
      %c0_i64_13 = arith.constant 0 : i64
      %53 = arith.index_cast %arg46 : i32 to index
      %54 = arith.index_cast %c0_i32 : i32 to index
      %55 = arith.index_cast %c8_i32 : i32 to index
      %56 = arith.index_cast %c1_i32 : i32 to index
      %57 = arith.index_cast %arg45 : i32 to index
      %58 = arith.index_cast %7 : i32 to index
      %59 = arith.index_cast %10 : i32 to index
      %60 = arith.index_cast %c1_i32 : i32 to index
      %61 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6] -> ((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s6) * ((-s1 + s2 + s3 - 1) floordiv s3))>()[%53, %54, %55, %56, %57, %58, %60]
      %62 = arith.index_cast %61 : index to i64
      %c0_i64_14 = arith.constant 0 : i64
      %63 = hivm.hir.pointer_cast(%c16384_i64, %c251904_i64) : memref<32x8x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %63 {hivm.multi_buffer = 2 : i32} : memref<32x8x16x16xbf16, #hivm.address_space<cbuf>>
      %64 = hivm.hir.pointer_cast(%c165888_i64, %c401408_i64) : memref<8x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %64 {hivm.multi_buffer = 2 : i32} : memref<8x1x16x16xbf16, #hivm.address_space<cbuf>>
      %65 = hivm.hir.pointer_cast(%c147456_i64, %c382976_i64) : memref<4x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %65 {hivm.multi_buffer = 2 : i32} : memref<4x1x16x16xbf16, #hivm.address_space<cbuf>>
      %66 = hivm.hir.pointer_cast(%c0_i64_5, %c235520_i64) : memref<32x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %66 {hivm.multi_buffer = 2 : i32} : memref<32x1x16x16xbf16, #hivm.address_space<cbuf>>
      %67 = hivm.hir.pointer_cast(%c149504_i64, %c385024_i64) : memref<4x8x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %67 {hivm.multi_buffer = 2 : i32} : memref<4x8x16x16xbf16, #hivm.address_space<cbuf>>
      %68 = arith.muli %arg46, %c128_i32 : i32
      %cast = memref.cast %66 : memref<32x1x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %42]
      hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_6 : memref<16x512xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
      %69 = arith.index_cast %68 : i32 to index
      %70 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 * s2)>()[%27, %69, %18]
      %reinterpret_cast_15 = memref.reinterpret_cast %arg8 to offset: [%70], sizes: [128, 512], strides: [%18, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<128x512xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
      %cast_16 = memref.cast %63 : memref<32x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %41]
      hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_15 : memref<128x512xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_16 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      %71 = hivm.hir.pointer_cast(%c0_i64_5) : memref<8x1x16x16xf32, #hivm.address_space<cc>>
      %cast_17 = memref.cast %71 : memref<8x1x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      hivm.hir.mmadL1 {b_transpose} ins(%cast, %cast_16, %true, %c16, %c512, %c128 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_17 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c1_i64, %c0_i64, %42, %41, %62, %c0_i64_14, %c1_i64_3 : i64, i64, i64, i64, i64, i64, i64)
      %cast_18 = memref.cast %65 : memref<4x1x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %40]
      hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_7 : memref<16x64xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_18 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID3>]
      %72 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 * s2)>()[%28, %69, %19]
      %reinterpret_cast_19 = memref.reinterpret_cast %arg9 to offset: [%72], sizes: [128, 64], strides: [%19, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<128x64xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
      %cast_20 = memref.cast %67 : memref<4x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %39]
      hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_19 : memref<128x64xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_20 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID2>]
      hivm.hir.mmadL1 {b_transpose, fixpipe_already_inserted = true} ins(%cast_18, %cast_20, %false, %c16, %c64, %c128 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_17 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c3_i64, %c2_i64, %c-1_i64_2, %39, %52, %c0_i64_13, %c1_i64_1 : i64, i64, i64, i64, i64, i64, i64)
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 0
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.fixpipe {enable_nz2nd} ins(%cast_17 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%view : memref<16x128xf32, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      annotation.mark %view : memref<16x128xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 1
      %cast_21 = memref.cast %64 : memref<8x1x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 1
      hivm.hir.pipe_barrier[<PIPE_MTE2>]
      hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast : memref<16x128xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_21 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID4>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID4>]
      scf.for %arg47 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
        %73 = arith.index_cast %arg47 : i32 to index
        %74 = arith.index_cast %c0_i32 : i32 to index
        %75 = arith.index_cast %c2_i32 : i32 to index
        %76 = arith.index_cast %c1_i32 : i32 to index
        %77 = arith.index_cast %arg46 : i32 to index
        %78 = arith.index_cast %c0_i32 : i32 to index
        %79 = arith.index_cast %c8_i32 : i32 to index
        %80 = arith.index_cast %c1_i32 : i32 to index
        %81 = arith.index_cast %arg45 : i32 to index
        %82 = arith.index_cast %7 : i32 to index
        %83 = arith.index_cast %10 : i32 to index
        %84 = arith.index_cast %c1_i32 : i32 to index
        %85 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10] -> ((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s7) * ((-s1 + s2 + s3 - 1) floordiv s3) + ((s8 - s9) floordiv s10) * (((-s1 + s2 + s3 - 1) floordiv s3) * ((-s5 + s6 + s7 - 1) floordiv s7)))>()[%73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %84]
        %86 = arith.index_cast %85 : index to i64
        %c0_i64_22 = arith.constant 0 : i64
        %87 = hivm.hir.pointer_cast(%c169984_i64, %c405504_i64) : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>>
        annotation.mark %87 {hivm.multi_buffer = 2 : i32} : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>>
        %88 = arith.muli %arg47, %c256_i32 : i32
        %89 = arith.index_cast %88 : i32 to index
        %90 = affine.apply affine_map<()[s0, s1, s2, s3] -> (s0 + s1 + s2 * s3)>()[%89, %27, %69, %18]
        %reinterpret_cast_23 = memref.reinterpret_cast %arg8 to offset: [%90], sizes: [128, 256], strides: [%18, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<128x256xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
        %cast_24 = memref.cast %87 : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>
        hivm.hir.pipe_barrier[<PIPE_ALL>]
        hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_23 : memref<128x256xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_24 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>) init_out_buffer = false
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID5>]
        %91 = hivm.hir.pointer_cast(%c8192_i64) : memref<16x1x16x16xf32, #hivm.address_space<cc>>
        %cast_25 = memref.cast %91 : memref<16x1x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
        hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
        hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_21, %cast_24, %true, %c16, %c128, %c256 : memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xbf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_25 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c-1_i64, %c5_i64, %c-1_i64, %c-1_i64, %86, %c0_i64_22, %c1_i64_0 : i64, i64, i64, i64, i64, i64, i64)
        hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID1>]
        %92 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%15, %89]
        %reinterpret_cast_26 = memref.reinterpret_cast %arg12 to offset: [%92], sizes: [16, 256], strides: [%16, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x256xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 3
        hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID1>]
        hivm.hir.fixpipe {enable_nz2nd} ins(%cast_25 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%reinterpret_cast_26 : memref<16x256xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
        hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 1
      }
      hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, %40]
    }
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID4>]
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID5>]
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID6>]
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID7>]
  }
  hivm.hir.wait_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID1>]
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 0
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 3
  return
}

// -----// IR Dump After InjectSync (hivm-inject-sync) //----- //
func.func @sparse_flash_attention_prefill_kernel_cvpipe_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg5: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg6: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg8: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg10: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg11: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg12: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg13: i32 {tt.divisibility = 16 : i32}, %arg14: i32 {tt.divisibility = 16 : i32}, %arg15: i32 {tt.divisibility = 16 : i32}, %arg16: i32 {tt.divisibility = 16 : i32}, %arg17: i32 {tt.divisibility = 16 : i32}, %arg18: i32 {tt.divisibility = 16 : i32}, %arg19: i32 {tt.divisibility = 16 : i32}, %arg20: i32 {tt.divisibility = 16 : i32}, %arg21: i32 {tt.divisibility = 16 : i32}, %arg22: i32 {tt.divisibility = 16 : i32}, %arg23: i32 {tt.divisibility = 16 : i32}, %arg24: i32 {tt.divisibility = 16 : i32}, %arg25: i32 {tt.divisibility = 16 : i32}, %arg26: i32 {tt.divisibility = 16 : i32}, %arg27: i32 {tt.divisibility = 16 : i32}, %arg28: i32 {tt.divisibility = 16 : i32}, %arg29: i32 {tt.divisibility = 16 : i32}, %arg30: i32 {tt.divisibility = 16 : i32}, %arg31: i32 {tt.divisibility = 16 : i32}, %arg32: i32 {tt.divisibility = 16 : i32}, %arg33: i32 {tt.divisibility = 16 : i32}, %arg34: i32 {tt.divisibility = 16 : i32}, %arg35: i32 {tt.divisibility = 16 : i32}, %arg36: f32, %arg37: i32, %arg38: i32, %arg39: i32, %arg40: i32, %arg41: i32, %arg42: i32, %arg43: i32, %arg44: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false]> : vector<45xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c67808_i64 = arith.constant 67808 : i64
  %c67296_i64 = arith.constant 67296 : i64
  %c50912_i64 = arith.constant 50912 : i64
  %c34528_i64 = arith.constant 34528 : i64
  %c34464_i64 = arith.constant 34464 : i64
  %c33952_i64 = arith.constant 33952 : i64
  %c33920_i64 = arith.constant 33920 : i64
  %c33856_i64 = arith.constant 33856 : i64
  %c33824_i64 = arith.constant 33824 : i64
  %c33760_i64 = arith.constant 33760 : i64
  %c33696_i64 = arith.constant 33696 : i64
  %c33664_i64 = arith.constant 33664 : i64
  %c33600_i64 = arith.constant 33600 : i64
  %c33536_i64 = arith.constant 33536 : i64
  %c29440_i64 = arith.constant 29440 : i64
  %c29376_i64 = arith.constant 29376 : i64
  %c28864_i64 = arith.constant 28864 : i64
  %c24768_i64 = arith.constant 24768 : i64
  %c24704_i64 = arith.constant 24704 : i64
  %c16512_i64 = arith.constant 16512 : i64
  %c8320_i64 = arith.constant 8320 : i64
  %c8256_i64 = arith.constant 8256 : i64
  %c8192_i64 = arith.constant 8192 : i64
  %c0_i64 = arith.constant 0 : i64
  %cst = arith.constant 0xFF800000 : f32
  %c128_i32 = arith.constant 128 : i32
  %cst_0 = arith.constant 2.000000e+00 : f32
  %c256_i32 = arith.constant 256 : i32
  %c0_i32 = arith.constant 0 : i32
  %c8_i32 = arith.constant 8 : i32
  %c2_i32 = arith.constant 2 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0 = arith.constant 0 : index
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg42, %arg43 : i32
  %1 = arith.muli %0, %arg44 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg44, %arg43 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg42 : i32
  %7 = hivm.hir.pointer_cast(%c0_i64) : memref<16x128xf32, #hivm.address_space<ub>>
  %collapse_shape = memref.collapse_shape %7 [[0, 1]] : memref<16x128xf32, #hivm.address_space<ub>> into memref<2048xf32, #hivm.address_space<ub>>
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.vbrc ins(%cst : f32) outs(%collapse_shape : memref<2048xf32, #hivm.address_space<ub>>)
  %8 = hivm.hir.pointer_cast(%c8192_i64) : memref<16xf32, #hivm.address_space<ub>>
  hivm.hir.vbrc ins(%cst : f32) outs(%8 : memref<16xf32, #hivm.address_space<ub>>)
  %9 = arith.muli %6, %arg41 : i32
  %10 = arith.addi %6, %c1_i32 : i32
  %11 = arith.muli %10, %arg41 : i32
  %12 = arith.minsi %arg37, %11 : i32
  %13 = arith.muli %6, %arg32 : i32
  %14 = arith.muli %6, %arg34 : i32
  %15 = arith.index_cast %13 : i32 to index
  %16 = arith.index_cast %arg33 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg11 to offset: [%15], sizes: [16, 128], strides: [%16, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<16x128xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
  %17 = arith.index_cast %14 : i32 to index
  %18 = arith.index_cast %arg35 : i32 to index
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 0
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 3
  %19 = arith.index_cast %arg23 : i32 to index
  %20 = arith.index_cast %2 : i64 to index
  %21 = affine.apply affine_map<()[s0] -> (s0 * 8192)>()[%20]
  %view = memref.view %arg2[%21][] : memref<?xi8, #hivm.address_space<gm>> to memref<16x128xf32, #hivm.address_space<gm>>
  %22 = hivm.hir.get_sub_block_idx -> i64
  %23 = arith.index_cast %22 : i64 to index
  %24 = arith.cmpi eq, %23, %c0 : index
  scf.for %arg45 = %9 to %12 step %c1_i32  : i32 {
    %25 = arith.muli %arg45, %arg22 : i32
    %26 = arith.index_cast %25 : i32 to index
    %27 = hivm.hir.pointer_cast(%c8256_i64) : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.copy ins(%8 : memref<16xf32, #hivm.address_space<ub>>) outs(%27 : memref<16xf32, #hivm.address_space<ub>>)
    %28 = scf.for %arg46 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg47 = %27) -> (memref<16xf32, #hivm.address_space<ub>>)  : i32 {
      %29 = arith.muli %arg46, %c128_i32 : i32
      %30 = arith.index_cast %29 : i32 to index
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 1
      %31 = hivm.hir.pointer_cast(%c8320_i64) : memref<16x128xf32, #hivm.address_space<ub>>
      %collapse_shape_1 = memref.collapse_shape %view [[0, 1]] : memref<16x128xf32, #hivm.address_space<gm>> into memref<2048xf32, #hivm.address_space<gm>>
      %collapse_shape_2 = memref.collapse_shape %31 [[0, 1]] : memref<16x128xf32, #hivm.address_space<ub>> into memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.load ins(%collapse_shape_1 : memref<2048xf32, #hivm.address_space<gm>>) outs(%collapse_shape_2 : memref<2048xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 0
      %32 = hivm.hir.pointer_cast(%c8320_i64) : memref<16x128xf32, #hivm.address_space<ub>>
      %collapse_shape_3 = memref.collapse_shape %32 [[0, 1]] : memref<16x128xf32, #hivm.address_space<ub>> into memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vmul ins(%collapse_shape_2, %arg36 : memref<2048xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_3 : memref<2048xf32, #hivm.address_space<ub>>)
      %33 = affine.max affine_map<()[s0] -> (1024, s0)>()[%30]
      %34 = affine.min affine_map<()[s0, s1] -> (s1 + 128, s0)>()[%33, %30]
      %35 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%34, %30]
      %subview = memref.subview %32[0, 0] [16, %35] [1, 1] : memref<16x128xf32, #hivm.address_space<ub>> to memref<16x?xf32, strided<[128, 1]>, #hivm.address_space<ub>>
      %36 = hivm.hir.pointer_cast(%c16512_i64) : memref<16x128xf32, #hivm.address_space<ub>>
      %collapse_shape_4 = memref.collapse_shape %36 [[0, 1]] : memref<16x128xf32, #hivm.address_space<ub>> into memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.copy ins(%collapse_shape : memref<2048xf32, #hivm.address_space<ub>>) outs(%collapse_shape_4 : memref<2048xf32, #hivm.address_space<ub>>)
      %subview_5 = memref.subview %36[0, 0] [16, %35] [1, 1] : memref<16x128xf32, #hivm.address_space<ub>> to memref<16x?xf32, strided<[128, 1]>, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.copy ins(%subview : memref<16x?xf32, strided<[128, 1]>, #hivm.address_space<ub>>) outs(%subview_5 : memref<16x?xf32, strided<[128, 1]>, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      %37 = hivm.hir.pointer_cast(%c24704_i64) : memref<16x1xf32, #hivm.address_space<ub>>
      %38 = hivm.hir.pointer_cast(%c24768_i64) : memref<1024xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vreduce <max> ins(%36 : memref<16x128xf32, #hivm.address_space<ub>>) outs(%37 : memref<16x1xf32, #hivm.address_space<ub>>) temp_buffer(%38 : memref<1024xf32, #hivm.address_space<ub>>) reduce_dims = [1]
      %collapse_shape_6 = memref.collapse_shape %37 [[0, 1]] : memref<16x1xf32, #hivm.address_space<ub>> into memref<16xf32, #hivm.address_space<ub>>
      %39 = hivm.hir.pointer_cast(%c16512_i64) : memref<16x128xf32, #hivm.address_space<ub>>
      %40 = hivm.hir.pointer_cast(%c28864_i64) : memref<128xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsub ins(%36, %37 : memref<16x128xf32, #hivm.address_space<ub>>, memref<16x1xf32, #hivm.address_space<ub>>) outs(%39 : memref<16x128xf32, #hivm.address_space<ub>>) temp_buffer(%40 : memref<128xf32, #hivm.address_space<ub>>) broadcast = [1]
      %41 = hivm.hir.pointer_cast(%c16512_i64) : memref<16x128xf32, #hivm.address_space<ub>>
      %collapse_shape_7 = memref.collapse_shape %39 [[0, 1]] : memref<16x128xf32, #hivm.address_space<ub>> into memref<2048xf32, #hivm.address_space<ub>>
      %collapse_shape_8 = memref.collapse_shape %41 [[0, 1]] : memref<16x128xf32, #hivm.address_space<ub>> into memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%collapse_shape_7 : memref<2048xf32, #hivm.address_space<ub>>) outs(%collapse_shape_8 : memref<2048xf32, #hivm.address_space<ub>>)
      %42 = hivm.hir.pointer_cast(%c29376_i64) : memref<16x1xf32, #hivm.address_space<ub>>
      %43 = hivm.hir.pointer_cast(%c29440_i64) : memref<1024xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vreduce <sum> ins(%41 : memref<16x128xf32, #hivm.address_space<ub>>) outs(%42 : memref<16x1xf32, #hivm.address_space<ub>>) temp_buffer(%43 : memref<1024xf32, #hivm.address_space<ub>>) reduce_dims = [1]
      %collapse_shape_9 = memref.collapse_shape %42 [[0, 1]] : memref<16x1xf32, #hivm.address_space<ub>> into memref<16xf32, #hivm.address_space<ub>>
      %44 = hivm.hir.pointer_cast(%c33536_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vln ins(%collapse_shape_9 : memref<16xf32, #hivm.address_space<ub>>) outs(%44 : memref<16xf32, #hivm.address_space<ub>>)
      %45 = hivm.hir.pointer_cast(%c33536_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vadd ins(%collapse_shape_6, %44 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%45 : memref<16xf32, #hivm.address_space<ub>>)
      %46 = hivm.hir.pointer_cast(%c33600_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vadd ins(%arg47, %45 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%46 : memref<16xf32, #hivm.address_space<ub>>)
      %47 = hivm.hir.pointer_cast(%c33600_i64) : memref<16xf32, #hivm.address_space<ub>>
      %48 = hivm.hir.pointer_cast(%c33664_i64) : memref<8xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vdiv ins(%46, %cst_0 : memref<16xf32, #hivm.address_space<ub>>, f32) outs(%47 : memref<16xf32, #hivm.address_space<ub>>) temp_buffer(%48 : memref<8xf32, #hivm.address_space<ub>>)
      %49 = hivm.hir.pointer_cast(%c33696_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsub ins(%arg47, %47 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%49 : memref<16xf32, #hivm.address_space<ub>>)
      %50 = hivm.hir.pointer_cast(%c33696_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%49 : memref<16xf32, #hivm.address_space<ub>>) outs(%50 : memref<16xf32, #hivm.address_space<ub>>)
      %51 = hivm.hir.pointer_cast(%c33760_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.vsub ins(%45, %47 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%51 : memref<16xf32, #hivm.address_space<ub>>)
      %52 = hivm.hir.pointer_cast(%c33760_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%51 : memref<16xf32, #hivm.address_space<ub>>) outs(%52 : memref<16xf32, #hivm.address_space<ub>>)
      %53 = hivm.hir.pointer_cast(%c33696_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vadd ins(%50, %52 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%53 : memref<16xf32, #hivm.address_space<ub>>)
      %54 = hivm.hir.pointer_cast(%c33696_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vln ins(%53 : memref<16xf32, #hivm.address_space<ub>>) outs(%54 : memref<16xf32, #hivm.address_space<ub>>)
      %55 = hivm.hir.pointer_cast(%c33696_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vadd ins(%47, %54 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%55 : memref<16xf32, #hivm.address_space<ub>>)
      %56 = hivm.hir.pointer_cast(%c33824_i64) : memref<16xi1, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vcmp ins(%55, %55 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%56 : memref<16xi1, #hivm.address_space<ub>>)
      %57 = hivm.hir.pointer_cast(%c33824_i64) : memref<16xi1, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vnot ins(%56 : memref<16xi1, #hivm.address_space<ub>>) outs(%57 : memref<16xi1, #hivm.address_space<ub>>)
      %58 = hivm.hir.pointer_cast(%c33856_i64) : memref<16xf32, #hivm.address_space<ub>>
      %59 = hivm.hir.pointer_cast(%c33920_i64) : memref<8xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsel ins(%57, %45, %55 : memref<16xi1, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%58 : memref<16xf32, #hivm.address_space<ub>>) temp_buffer(%59 : memref<8xf32, #hivm.address_space<ub>>)
      %60 = hivm.hir.pointer_cast(%c33536_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsub ins(%45, %58 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%60 : memref<16xf32, #hivm.address_space<ub>>)
      %61 = hivm.hir.pointer_cast(%c33536_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%60 : memref<16xf32, #hivm.address_space<ub>>) outs(%61 : memref<16xf32, #hivm.address_space<ub>>)
      %62 = hivm.hir.pointer_cast(%c16512_i64) : memref<16x128xf32, #hivm.address_space<ub>>
      %63 = hivm.hir.pointer_cast(%c33952_i64) : memref<128xf32, #hivm.address_space<ub>>
      hivm.hir.vdiv ins(%41, %42 : memref<16x128xf32, #hivm.address_space<ub>>, memref<16x1xf32, #hivm.address_space<ub>>) outs(%62 : memref<16x128xf32, #hivm.address_space<ub>>) temp_buffer(%63 : memref<128xf32, #hivm.address_space<ub>>) broadcast = [1]
      %64 = hivm.hir.pointer_cast(%c16512_i64) : memref<16x128xbf16, #hivm.address_space<ub>>
      %collapse_shape_10 = memref.collapse_shape %62 [[0, 1]] : memref<16x128xf32, #hivm.address_space<ub>> into memref<2048xf32, #hivm.address_space<ub>>
      %collapse_shape_11 = memref.collapse_shape %64 [[0, 1]] : memref<16x128xbf16, #hivm.address_space<ub>> into memref<2048xbf16, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vcast ins(%collapse_shape_10 : memref<2048xf32, #hivm.address_space<ub>>) outs(%collapse_shape_11 : memref<2048xbf16, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 2
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      scf.if %24 {
        hivm.hir.store ins(%64 : memref<16x128xbf16, #hivm.address_space<ub>>) outs(%reinterpret_cast : memref<16x128xbf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
      } {limit_sub_block_id0}
      hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_S>] flag = 1
      %65 = hivm.hir.pointer_cast(%c34464_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.vsub ins(%arg47, %58 : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%65 : memref<16xf32, #hivm.address_space<ub>>)
      %66 = hivm.hir.pointer_cast(%c34464_i64) : memref<16xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%65 : memref<16xf32, #hivm.address_space<ub>>) outs(%66 : memref<16xf32, #hivm.address_space<ub>>)
      %expand_shape = memref.expand_shape %66 [[0, 1]] output_shape [16, 1] : memref<16xf32, #hivm.address_space<ub>> into memref<16x1xf32, #hivm.address_space<ub>>
      %expand_shape_12 = memref.expand_shape %61 [[0, 1]] output_shape [16, 1] : memref<16xf32, #hivm.address_space<ub>> into memref<16x1xf32, #hivm.address_space<ub>>
      scf.for %arg48 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
        %67 = arith.muli %arg48, %c256_i32 : i32
        %68 = arith.index_cast %67 : i32 to index
        %69 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%17, %68]
        %reinterpret_cast_13 = memref.reinterpret_cast %arg12 to offset: [%69], sizes: [16, 256], strides: [%18, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x256xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
        %70 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%26, %68]
        %reinterpret_cast_14 = memref.reinterpret_cast %arg7 to offset: [%70], sizes: [16, 256], strides: [%19, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x256xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
        %71 = hivm.hir.pointer_cast(%c34528_i64) : memref<16x256xf32, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
        hivm.hir.load ins(%reinterpret_cast_14 : memref<16x256xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%71 : memref<16x256xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID1>]
        %72 = hivm.hir.pointer_cast(%c50912_i64) : memref<16x256xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 1
        hivm.hir.load ins(%reinterpret_cast_13 : memref<16x256xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%72 : memref<16x256xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID2>]
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 3
        %73 = hivm.hir.pointer_cast(%c34528_i64) : memref<16x256xf32, #hivm.address_space<ub>>
        %74 = hivm.hir.pointer_cast(%c67296_i64) : memref<128xf32, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID1>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vmul ins(%71, %expand_shape : memref<16x256xf32, #hivm.address_space<ub>>, memref<16x1xf32, #hivm.address_space<ub>>) outs(%73 : memref<16x256xf32, #hivm.address_space<ub>>) temp_buffer(%74 : memref<128xf32, #hivm.address_space<ub>>) broadcast = [1]
        %75 = hivm.hir.pointer_cast(%c50912_i64) : memref<16x256xf32, #hivm.address_space<ub>>
        %76 = hivm.hir.pointer_cast(%c67808_i64) : memref<128xf32, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID2>]
        hivm.hir.vmul ins(%72, %expand_shape_12 : memref<16x256xf32, #hivm.address_space<ub>>, memref<16x1xf32, #hivm.address_space<ub>>) outs(%75 : memref<16x256xf32, #hivm.address_space<ub>>) temp_buffer(%76 : memref<128xf32, #hivm.address_space<ub>>) broadcast = [1]
        %77 = hivm.hir.pointer_cast(%c34528_i64) : memref<16x256xf32, #hivm.address_space<ub>>
        %collapse_shape_15 = memref.collapse_shape %73 [[0, 1]] : memref<16x256xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        %collapse_shape_16 = memref.collapse_shape %75 [[0, 1]] : memref<16x256xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        %collapse_shape_17 = memref.collapse_shape %77 [[0, 1]] : memref<16x256xf32, #hivm.address_space<ub>> into memref<4096xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vadd ins(%collapse_shape_15, %collapse_shape_16 : memref<4096xf32, #hivm.address_space<ub>>, memref<4096xf32, #hivm.address_space<ub>>) outs(%collapse_shape_17 : memref<4096xf32, #hivm.address_space<ub>>)
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID1>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID1>]
        scf.if %24 {
          hivm.hir.store ins(%77 : memref<16x256xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_14 : memref<16x256xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
        } {limit_sub_block_id0}
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
      }
      hivm.hir.copy ins(%58 : memref<16xf32, #hivm.address_space<ub>>) outs(%arg47 : memref<16xf32, #hivm.address_space<ub>>)
      scf.yield %arg47 : memref<16xf32, #hivm.address_space<ub>>
    }
  }
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag = 2
  return
}

ld.lld: warning: -z separate-code and -z separate-loadable-segments will be ignored
warning: overriding the module target triple with x86_64-unknown-linux-gnu [-Woverride-module]
1 warning generated.
warning: overriding the module target triple with x86_64-unknown-linux-gnu [-Woverride-module]
1 warning generated.
