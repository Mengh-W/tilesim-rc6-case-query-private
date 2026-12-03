from core.frontend.adaptor.hivm.vf_lowering import _lower_hivm_vf_call
"""Real HiVM reductions must preserve SSA scope and align-store state."""
from dataclasses import asdict
import pytest
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.hivm.hivm_parser import parse_vector_function_instructions
from core.frontend.adaptor.mir_utils import OpNode
import core.backend.evaluation.duration_provider  # Initialize backend registrations.
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program


def lower(text):
    if '%mask' in text and '%mask =' not in text:
        text = '%all = arith.constant 0 : i32\n%mask = "hivm_regbaseintrins.intr.hivm.pge.b32"(%all, %all) : (i32, i32) -> vector<256xi1>\n' + text
    raw = [asdict(i) for i in parse_vector_function_instructions(text.strip().splitlines())]
    op = _lower_hivm_vf_call(OpNode(TileOpCode.VF_BEGIN, attrs={'_hivm_vf_call': {
        'source_op':'hivm.vector_function', 'callee':'reduction', 'body_present':True,
        '_vf_instructions':raw, '_vf_formals':[]}}), {})
    return vf_ir_to_vfsim_program(op.attrs['_vf_root'])


def test_post_update_align_state_is_not_a_vector_store_source(tmp_path):
    program = lower('''
%c0 = arith.constant 0 : i32
%c1 = arith.constant 1 : i32
%c2 = arith.constant 2 : i32
%state = "hivm_regbaseintrins.intr.hivm.init.vector.align.data"() : () -> vector<32xi8>
%result:2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%s = %state, %p = %ptr) -> (vector<32xi8>, !llvm.ptr<6>) : i32 {
  %v = "hivm_regbaseintrins.intr.hivm.vbr"(%one) : (f32) -> vector<64xf32>
  %pair = "hivm_regbaseintrins.intr.hivm.vstus.post.f32"(%v, %p, %c1, %s) : (vector<64xf32>, !llvm.ptr<6>, i32, vector<32xi8>) -> !llvm.struct<(vector<32xi8>, ptr<6>)>
  %next_s = llvm.extractvalue %pair[0] : !llvm.struct<(vector<32xi8>, ptr<6>)>
  %next_p = llvm.extractvalue %pair[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
  scf.yield %next_s, %next_p : vector<32xi8>, !llvm.ptr<6>
}
"hivm_regbaseintrins.intr.hivm.vstas"(%result#0, %result#1, %c0, %c0) : (vector<32xi8>, !llvm.ptr<6>, i32, i32) -> ()
''')
    append = program.body[0].body[-1]
    flush = program.body[-1]
    assert append.op == 'VSTUS' and flush.op == 'VSTAS'
    assert flush.src == []
    assert append.config['align_state_id'] == flush.config['align_state_id']
    assert flush.form == 'fp32'
    from vfsimulator import predict_from_program
    program.params={'max_cycles':2000}
    result=predict_from_program(program, out_dir=tmp_path)
    assert 0 < result['cycles'] < 2000


def test_sibling_regions_do_not_share_same_typed_ssa_results():
    text='''
%c0 = arith.constant 0 : i32
%c1 = arith.constant 1 : i32
scf.for %i = %c0 to %c1 step %c1 : i32 {
  %v = "hivm_regbaseintrins.intr.hivm.vbr"(%x) : (f32) -> vector<64xf32>
  "hivm_regbaseintrins.intr.hivm.vstsx1.v64f32"(%v, %ptr, %c0, %c1, %c0) : (vector<64xf32>, !llvm.ptr<6>, i32, i32, i32) -> ()
}
scf.for %i = %c0 to %c1 step %c1 : i32 {
  %v = "hivm_regbaseintrins.intr.hivm.vbr"(%y) : (f32) -> vector<64xf32>
  "hivm_regbaseintrins.intr.hivm.vstsx1.v64f32"(%v, %ptr, %c0, %c1, %c0) : (vector<64xf32>, !llvm.ptr<6>, i32, i32, i32) -> ()
}
'''
    items=parse_vector_function_instructions(text.strip().splitlines())
    assert items[0].results != items[2].results
    assert items[0].results[0] == items[1].operands[0]
    assert items[2].results[0] == items[3].operands[0]


def test_reduction_backedge_and_result_keep_the_accumulator_dependency():
    text='''
%c0 = arith.constant 0 : i32
%c1 = arith.constant 1 : i32
%c4 = arith.constant 4 : i32
%init = "hivm_regbaseintrins.intr.hivm.vbr"(%zero) : (f32) -> vector<64xf32>
%sum = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (vector<64xf32>) : i32 {
  %next = "hivm_regbaseintrins.intr.hivm.vadd.s.x"(%acc, %data, %mask) : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>
  scf.yield %next : vector<64xf32>
}
"hivm_regbaseintrins.intr.hivm.vstsx1.v64f32"(%sum, %ptr, %c0, %c1, %c0) : (vector<64xf32>, !llvm.ptr<6>, i32, i32, i32) -> ()
'''
    init,add,store=parse_vector_function_instructions(text.strip().splitlines())
    assert init.results[0] == add.operands[0] == add.results[0] == store.operands[0]
    assert add.loop_path[0][1] == 4


def test_bitcast_store_keeps_conversion_dependency(tmp_path):
    program = lower('''
%v = "hivm_regbaseintrins.intr.hivm.vbr"(%one) : (f32) -> vector<64xf32>
%half = "hivm_regbaseintrins.intr.hivm.vcvtff.f322f16.x"(%v, %mask, %zero) : (vector<64xf32>, vector<256xi1>, i32) -> vector<128xf16>
%bits = llvm.bitcast %half : vector<128xf16> to vector<64xf32>
"hivm_regbaseintrins.intr.hivm.vstsx1.v64f32"(%bits, %ptr, %zero, %one, %zero) : (vector<64xf32>, !llvm.ptr<6>, i32, i32, i32) -> ()
''')
    cvt = next(n for n in program.body if n.op == 'VCVT_F32_TO_F16')
    store = next(n for n in program.body if n.op == 'VSTS')
    assert cvt.dst[0] == store.src[0]
    from vfsimulator import predict_from_program
    program.params = {'max_cycles': 2000}
    assert 0 < predict_from_program(program, out_dir=tmp_path)['cycles'] < 2000


def test_load_pair_keeps_both_results_and_backend_load_class(tmp_path):
    program = lower('''
%zero = arith.constant 0 : i32
%dist = arith.constant 19 : i32
%pair = "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"(%ptr, %zero, %dist, %zero) : (!llvm.ptr<6>, i32, i32, i32) -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
%a = llvm.extractvalue %pair[0] : !llvm.struct<(vector<64xf32>, vector<64xf32>)>
%b = llvm.extractvalue %pair[1] : !llvm.struct<(vector<64xf32>, vector<64xf32>)>
%sum = "hivm_regbaseintrins.intr.hivm.vadd.s.x"(%a, %b, %mask) : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>
''')
    load = next(n for n in program.body if n.op == 'VLDS')
    add = next(n for n in program.body if n.op == 'VADD')
    assert len(load.dst) == 2 and load.dst[0] != load.dst[1]
    assert add.src[:2] == load.dst
    from vfsimulator import predict_from_program
    result = predict_from_program(program, out_dir=tmp_path)
    assert result['cycles'] > 0
    assert load.config['catalog_mode'] == 'DINTLV_B32'
    assert load.memory_accesses[0].span == 128
    import json
    warning_path = tmp_path / 'model_warnings.json'
    warnings = json.loads(warning_path.read_text()) if warning_path.exists() else {}
    assert not any(w.get('op') == 'VLDSX2' for w in warnings.get('instruction_fallback_warnings', []))


def test_unaligned_load_state_is_dependency_not_post_pointer(tmp_path):
    program = lower('''
%state = "hivm_regbaseintrins.intr.hivm.vldas"(%ptr) : (!llvm.ptr<6>) -> vector<32xi8>
%triple = "hivm_regbaseintrins.intr.hivm.vldus.post.f16"(%ptr, %state, %inc) : (!llvm.ptr<6>, vector<32xi8>, i32) -> !llvm.struct<(vector<128xf16>, vector<32xi8>, ptr<6>)>
%v = llvm.extractvalue %triple[0] : !llvm.struct<(vector<128xf16>, vector<32xi8>, ptr<6>)>
%next_state = llvm.extractvalue %triple[1] : !llvm.struct<(vector<128xf16>, vector<32xi8>, ptr<6>)>
%next_ptr = llvm.extractvalue %triple[2] : !llvm.struct<(vector<128xf16>, vector<32xi8>, ptr<6>)>
''')
    init, load = program.body
    assert init.dst == [] and len(load.dst) == 1
    assert init.config['align_state_id'] == load.config['align_state_id']
    assert init.config['align_state_operation'] == 'load_init'
    assert load.config['align_state_operation'] == 'load_use'
    from vfsimulator import predict_from_program
    assert predict_from_program(program, out_dir=tmp_path)['cycles'] > 0


def test_predicate_store_and_flush_preserve_byte_form_and_generation(tmp_path):
    program = lower('''
%v = "hivm_regbaseintrins.intr.hivm.vbr"(%one) : (f32) -> vector<64xf32>
%mask = "hivm_regbaseintrins.intr.hivm.vcmp.lt.s"(%v, %v) : (vector<64xf32>, vector<64xf32>) -> vector<256xi1>
%state = "hivm_regbaseintrins.intr.hivm.init.vector.align.data"() : () -> vector<32xi8>
%pair = "hivm_regbaseintrins.intr.hivm.pstu.b32"(%mask, %ptr, %state) : (vector<256xi1>, !llvm.ptr<6>, vector<32xi8>) -> !llvm.struct<(vector<32xi8>, ptr<6>)>
%s = llvm.extractvalue %pair[0] : !llvm.struct<(vector<32xi8>, ptr<6>)>
%p = llvm.extractvalue %pair[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
"hivm_regbaseintrins.intr.hivm.vstas"(%s, %p, %zero, %zero) : (vector<32xi8>, !llvm.ptr<6>, i32, i32) -> ()
''')
    store, flush = program.body[-2:]
    assert store.op == 'PSTU' and store.form == 'b32'
    assert flush.op == 'VSTAS' and flush.form == 'b32'
    assert store.config['align_state_id'] == flush.config['align_state_id']
    from vfsimulator import predict_from_program
    result = predict_from_program(program, out_dir=tmp_path)
    assert result['cycles'] > 0
    assert program.values[store.src[0]].storage.value == 'PredicateRegister'
    assert store.memory_accesses[0].post_update_delta_bytes == 8
    assert store.memory_accesses[0].span == 2


def test_unknown_dual_load_mode_is_not_guessed():
    with pytest.raises(ValueError, match='mode 19'):
        lower('''
%z = arith.constant 0 : i32
%bad = arith.constant 18 : i32
%pair = "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"(%ptr, %z, %bad, %z) : (!llvm.ptr<6>, i32, i32, i32) -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
''')


def test_alignment_state_survives_chained_load_results(tmp_path):
    program = lower('''
%s = "hivm_regbaseintrins.intr.hivm.vldas"(%ptr) : (!llvm.ptr<6>) -> vector<32xi8>
%a = "hivm_regbaseintrins.intr.hivm.vldus.post.f16"(%ptr, %s, %inc) : (!llvm.ptr<6>, vector<32xi8>, i32) -> !llvm.struct<(vector<128xf16>, vector<32xi8>, ptr<6>)>
%next = llvm.extractvalue %a[1] : !llvm.struct<(vector<128xf16>, vector<32xi8>, ptr<6>)>
%b = "hivm_regbaseintrins.intr.hivm.vldus.post.f16"(%ptr, %next, %inc) : (!llvm.ptr<6>, vector<32xi8>, i32) -> !llvm.struct<(vector<128xf16>, vector<32xi8>, ptr<6>)>
''')
    assert len({n.config['align_state_id'] for n in program.body}) == 1
    assert [len(n.dst) for n in program.body] == [0, 1, 1]
    from vfsimulator import predict_from_program
    assert predict_from_program(program, out_dir=tmp_path)['cycles'] > 0


def test_vci_direction_is_configuration_not_data():
    segment = lower('''%c0 = llvm.mlir.constant(0 : i32) : i32
%index = "hivm_regbaseintrins.intr.hivm.vci"(%c0, %c0) : (i32, i32) -> vector<64xi32>''')
    instruction = segment.body[0]
    assert len(instruction.src) == 1
    assert instruction.config['order'] == 'INC_ORDER'


def test_movvp_part_is_configuration_and_output_is_predicate(tmp_path):
    from vfsimulator import predict_from_program
    program = lower('''%c0 = llvm.mlir.constant(0 : i32) : i32
%data = "hivm_regbaseintrins.intr.hivm.vbr"(%c0) : (i32) -> vector<64xi32>
%predicate = "hivm_regbaseintrins.intr.hivm.movvp"(%data, %c0) : (vector<64xi32>, i32) -> vector<256xi1>''')
    instruction = program.body[-1]
    assert len(instruction.src) == 1
    assert instruction.config['part'] == '0'
    assert instruction.form == 'b32'
    assert program.values[instruction.dst[0]].storage.value == 'PredicateRegister'
    assert predict_from_program(program, out_dir=str(tmp_path))['cycles'] > 0
