// Minimal adapter example: group counts are runtime data, not tensor shapes.
module {
  func.func @runtime_control(%arg0: memref<3xi32, #hivm.address_space<gm>>, %arg1: index, %arg2: memref<128xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ub = hivm.hir.pointer_cast(%c0) : memref<128xf16, #hivm.address_space<ub>>
    scf.for %group = %c0 to %arg1 step %c1 {
      %count_i32 = memref.load %arg0[%group] : memref<3xi32, #hivm.address_space<gm>>
      %count = arith.index_cast %count_i32 : i32 to index
      scf.for %block = %c0 to %count step %c1 {
        hivm.hir.load ins(%arg2 : memref<128xf16, #hivm.address_space<gm>>) outs(%ub : memref<128xf16, #hivm.address_space<ub>>)
      }
    }
    return
  }
}
