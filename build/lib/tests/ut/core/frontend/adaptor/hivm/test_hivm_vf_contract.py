from core.frontend.adaptor.hivm.vf_lowering import _lower_hivm_vf_call
"""VF adapter contracts: real intrinsic semantics and allocation-relative addresses."""
from dataclasses import asdict
import pytest
import core.backend.evaluation.duration_provider
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.hivm.hivm_parser import parse_vector_function_instructions, _scope_vector_function_lines
from core.frontend.adaptor.hivm.vf_address import vector_pointer_descriptors
from core.frontend.adaptor.mir_utils import  OpNode
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program, _validate_hivm_dataflow


def lower(text, **kwargs):
    raw = [asdict(i) for i in parse_vector_function_instructions(text.strip().splitlines(), **kwargs)]
    op = _lower_hivm_vf_call(OpNode(TileOpCode.VF_BEGIN, attrs={'_hivm_vf_call': {
        'source_op':'hivm.vector_function', 'callee':'fixture', '_vf_instructions':raw,
        '_vf_formals':[]}}), {})
    return vf_ir_to_vfsim_program(op.attrs['_vf_root'])


def test_bf16_conversion_is_a_real_producer_not_a_placeholder():
    program = lower('''
%x = "hivm_regbaseintrins.intr.hivm.vldsx1.v128bf16"(%ptr, %zero, %zero, %zero) : (!llvm.ptr<6>, i32, i32, i32) -> vector<128xbf16>
%y = "hivm_regbaseintrins.intr.hivm.vcvtff.bf162f32.x"(%x, %mask, %zero) : (vector<128xbf16>, vector<256xi1>, i32) -> vector<64xf32>
"hivm_regbaseintrins.intr.hivm.vstsx1.v64f32"(%y, %out, %zero, %zero, %zero) : (vector<64xf32>, !llvm.ptr<6>, i32, i32, i32) -> ()
''')
    convert = program.body[1]
    assert convert.op == 'VCVT_BF16_TO_F32'
    assert len(convert.src) == 2 and len(convert.dst) == 1
    assert program.values[convert.src[1]].storage.value == 'PredicateRegister'
    store = next(n for n in program.body if n.op == 'VSTS')
    assert convert.dst[0] == store.src[0]
    assert program.values[convert.src[0]].dtype == 'bf16'
    assert program.values[convert.dst[0]].dtype == 'fp32'
    # Missing backend timing/catalog coverage is delegated to VFSim, with the
    # real conversion identity and complete producer chain left intact.
    _validate_hivm_dataflow(program)



@pytest.mark.parametrize('opcode', ['vintlv','vdintlv'])
def test_both_struct_results_keep_their_producer(opcode):
    text=f'''
%pair = "hivm_regbaseintrins.intr.hivm.{opcode}"(%a, %b) : (vector<128xf16>, vector<128xf16>) -> !llvm.struct<(vector<128xf16>, vector<128xf16>)>
%x = llvm.extractvalue %pair[0] : !llvm.struct<(vector<128xf16>, vector<128xf16>)>
%y = llvm.extractvalue %pair[1] : !llvm.struct<(vector<128xf16>, vector<128xf16>)>
%sum = "hivm_regbaseintrins.intr.hivm.vadd.x"(%x, %y, %mask) : (vector<128xf16>, vector<128xf16>, vector<256xi1>) -> vector<128xf16>
'''
    items=parse_vector_function_instructions(text.strip().splitlines())
    assert items[0].results == ['%pair#0','%pair#1']
    assert items[1].operands[:2] == items[0].results
    program=lower(text)
    assert program.body[0].dst == program.body[1].src[:2]


def test_predicate_store_and_flush_share_alignment_state():
    program=lower('''
%pair = "hivm_regbaseintrins.intr.hivm.pstu.b32"(%predicate, %ptr, %state) : (vector<256xi1>, !llvm.ptr<6>, vector<32xi8>) -> !llvm.struct<(vector<32xi8>, ptr<6>)>
%s = llvm.extractvalue %pair[0] : !llvm.struct<(vector<32xi8>, ptr<6>)>
%p = llvm.extractvalue %pair[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
"hivm_regbaseintrins.intr.hivm.vstas"(%s, %p, %zero, %zero) : (vector<32xi8>, !llvm.ptr<6>, i32, i32) -> ()
''')
    assert [n.op for n in program.body] == ['PSTU','VSTAS']
    assert program.body[0].config['align_state_id'] == program.body[1].config['align_state_id']
    assert program.body[0].src == ['%predicate']


def test_unknown_intrinsic_cannot_silently_erase_a_definition():
    with pytest.raises(ValueError, match='Unsupported HiVM intrinsic.*future.op'):
        lower('%x = "hivm_regbaseintrins.intr.hivm.future.op"(%src) : (vector<64xf32>) -> vector<64xf32>')


def test_unproduced_data_register_is_rejected_before_cycle_engine():
    program=lower('%x = "hivm_regbaseintrins.intr.hivm.vadd.x"(%missing, %missing, %mask) : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>')
    with pytest.raises(ValueError, match='no producer for %missing'):
        _validate_hivm_dataflow(program)


DESCRIPTORS='''
%base, %offset, %size, %stride = memref.extract_strided_metadata %arg0 : memref<2048xf16, #hivm.address_space<ub>> -> memref<f16, #hivm.address_space<ub>>, index, index, index
%view = memref.reinterpret_cast %base to offset: [64], sizes: [128], strides: [1] : memref<f16, #hivm.address_space<ub>> to memref<128xf16, #hivm.address_space<ub>>
%d = builtin.unrealized_conversion_cast %view : memref<128xf16, #hivm.address_space<ub>> to !llvm.struct<(ptr<6>, ptr<6>, i64)>
%aligned = llvm.extractvalue %d[1] : !llvm.struct<(ptr<6>, ptr<6>, i64)>
%off = llvm.extractvalue %d[2] : !llvm.struct<(ptr<6>, ptr<6>, i64)>
%p = llvm.getelementptr %aligned[%off] : (!llvm.ptr<6>, i64) -> !llvm.ptr<6>, f16
%p2 = llvm.getelementptr %aligned[128] : (!llvm.ptr<6>, i64) -> !llvm.ptr<6>, f16
'''


def test_memref_aligned_pointer_does_not_double_add_view_offset():
    d=vector_pointer_descriptors(DESCRIPTORS.strip().splitlines())
    assert d['%p'] == {'root':'%arg0','byte_offset':128}
    assert d['%p2'] == {'root':'%arg0','byte_offset':256}
    program=lower(DESCRIPTORS+'''
%x = "hivm_regbaseintrins.intr.hivm.vldsx1.v128f16"(%p, %z, %z, %z) : (!llvm.ptr<6>, i32, i32, i32) -> vector<128xf16>
"hivm_regbaseintrins.intr.hivm.vstsx1.v128f16"(%x, %p2, %z, %z, %z) : (vector<128xf16>, !llvm.ptr<6>, i32, i32, i32) -> ()
''')
    src,dst=program.values['%p'],program.values['%p2']
    assert src.storage_object_id == dst.storage_object_id == '%arg0'
    assert src.offsets == (64,) and dst.offsets == (128,)
    from vfsimulator.api.tilesim.adapter import program_to_canonical
    from vfsimulator.core.execution.prepare import CoreLoweringPass
    payload=CoreLoweringPass().lower(program_to_canonical(program))
    accesses=[i['memory_accesses'][0] for i in payload['program'] if i.get('memory_accesses')]
    assert accesses[0]['base_object_id'] == accesses[1]['base_object_id']
    assert accesses[0]['offset']['constant'] == 64
    assert accesses[1]['offset']['constant'] == 128


def test_loop_nonzero_start_and_step_are_preserved_in_addresses():
    lines='''
%c64 = arith.constant 64 : i32
%c320 = arith.constant 320 : i32
%c128 = arith.constant 128 : i32
%d = builtin.unrealized_conversion_cast %arg0 : memref<1024xf32, #hivm.address_space<ub>> to !llvm.struct<(ptr<6>, ptr<6>, i64)>
%base = llvm.extractvalue %d[1] : !llvm.struct<(ptr<6>, ptr<6>, i64)>
scf.for %i = %c64 to %c320 step %c128 : i32 {
  %p = llvm.getelementptr %base[%i] : (!llvm.ptr<6>, i32) -> !llvm.ptr<6>, f32
}
'''.strip().splitlines()
    d=vector_pointer_descriptors(_scope_vector_function_lines(lines),[('%arg0','memref<1024xf32>',{})])
    ptr=next(v for k,v in d.items() if k.startswith('%p__'))
    from core.common.static_expr import eval_static_expr
    assert eval_static_expr(ptr['byte_offset'],{'hivm_vf_loop_5':0}) == 256
    assert eval_static_expr(ptr['byte_offset'],{'hivm_vf_loop_5':1}) == 768


def test_non_aligned_load_is_not_flattened_to_an_ordinary_load():
    text='''
%zero = arith.constant 0 : i32
%align = "hivm_regbaseintrins.intr.hivm.vldas"(%ptr) : (!llvm.ptr<6>) -> vector<32xi8>
%pair = "hivm_regbaseintrins.intr.hivm.vldus.post.s32"(%ptr, %align, %n) : (!llvm.ptr<6>, vector<32xi8>, i32) -> !llvm.struct<(vector<64xi32>, vector<32xi8>, ptr<6>)>
%x = llvm.extractvalue %pair[0] : !llvm.struct<(vector<64xi32>, vector<32xi8>, ptr<6>)>
%predicate = "hivm_regbaseintrins.intr.hivm.movvp"(%x, %zero) : (vector<64xi32>, i32) -> vector<256xi1>
'''
    items=parse_vector_function_instructions(text.strip().splitlines())
    assert [i.inst for i in items] == ['VLDAS','VLDUS','MOVVP']
    assert items[1].results == ['%pair#0','%pair#1','%pair#2']
    assert items[2].operands[0] == items[1].results[0]
    program=lower(text)
    assert program.body[0].dst == []
    assert program.body[1].config['align_state_id'] == program.body[0].config['align_state_id']
    assert program.body[2].src[0] == program.body[1].dst[0]


def test_post_update_loop_does_not_alias_store_gep_to_undef_seed():
    text='''
%c0 = arith.constant 0 : i32
%c1 = arith.constant 1 : i32
%undef = llvm.mlir.undef : !llvm.ptr<6>
%state = "hivm_regbaseintrins.intr.hivm.init.vector.align.data"() : () -> vector<32xi8>
%out:2 = scf.for %i = %c0 to %c1 step %c1 iter_args(%s = %state, %p0 = %undef) -> (vector<32xi8>, !llvm.ptr<6>) : i32 {
'''+DESCRIPTORS+'''
%pair = "hivm_regbaseintrins.intr.hivm.vstus.post.f32"(%value, %p, %c1, %s) : (vector<64xf32>, !llvm.ptr<6>, i32, vector<32xi8>) -> !llvm.struct<(vector<32xi8>, ptr<6>)>
%next_s = llvm.extractvalue %pair[0] : !llvm.struct<(vector<32xi8>, ptr<6>)>
%next_p = llvm.extractvalue %pair[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
scf.yield %next_s, %next_p : vector<32xi8>, !llvm.ptr<6>
}
'''
    store=next(i for i in parse_vector_function_instructions(text.strip().splitlines()) if i.inst=='VSTUS')
    pointer=store.operands[1]
    assert pointer != '%undef'
    assert store.memory_operands[pointer] == {'root':'%arg0','byte_offset':128}


def test_formal_scalar_address_binding_is_preserved_until_runtime():
    text=DESCRIPTORS.replace('offset: [64]', 'offset: [%arg1]')+'''
%x = "hivm_regbaseintrins.intr.hivm.vldsx1.v128f16"(%p, %z, %z, %z) : (!llvm.ptr<6>, i32, i32, i32) -> vector<128xf16>
'''
    raw=[asdict(i) for i in parse_vector_function_instructions(text.strip().splitlines(),
         formals=[('%arg0','memref<2048xf16>',{}),('%arg1','i32',{})])]
    op=_lower_hivm_vf_call(OpNode(TileOpCode.VF_BEGIN,attrs={'_hivm_vf_call':{
        'source_op':'hivm.vector_function','callee':'fixture','_vf_instructions':raw,
        '_vf_scalar_bindings':{'vf_formal_arg1':'64 + outer * 128'}}}),{})
    program=vf_ir_to_vfsim_program(op.attrs['_vf_root'])
    from core.common.static_expr import eval_static_expr
    offset=program.values['%p'].offsets[0]
    assert eval_static_expr(offset,{'outer':2}) == 320


def test_caller_subviews_share_allocation_but_keep_distinct_byte_origins():
    from core.frontend.adaptor.mir_utils import TensorRef
    from core.common.entity import DType,MemLoc
    from core.backend.evaluation.duration_provider import _bind_vf_segment
    allocation=TensorRef('ub_alloc',[2048],DType.FP16,MemLoc.UB)
    text=DESCRIPTORS+'''
%x = "hivm_regbaseintrins.intr.hivm.vldsx1.v128f16"(%p, %z, %z, %z) : (!llvm.ptr<6>, i32, i32, i32) -> vector<128xf16>
'''
    raw=[asdict(i) for i in parse_vector_function_instructions(text.strip().splitlines())]
    def program(offset,env):
        view=TensorRef('view',[1024],DType.FP16,MemLoc.UB,raw_tensor=allocation,offsets=[offset])
        op=_lower_hivm_vf_call(OpNode(TileOpCode.VF_BEGIN,inputs=[view],attrs={'_hivm_vf_call':{
            'source_op':'hivm.vector_function','callee':'fixture','_vf_formals':['%arg0'],
            '_vf_instructions':raw}}),{})
        return vf_ir_to_vfsim_program(_bind_vf_segment(op.attrs['_vf_root'],env))
    a=program(64,{})
    b=program('256 if outer == 1 else 0',{'outer':1})
    assert a.values['%p'].storage_object_id == b.values['%p'].storage_object_id == 'ub_alloc'
    assert a.values['%p'].offsets == (128,)
    assert b.values['%p'].offsets == (320,)


def test_two_register_load_has_two_distinct_data_results():
    text='''
%zero = arith.constant 0 : i32
%mode = arith.constant 19 : i32
%pair = "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"(%ptr, %zero, %mode, %zero) : (!llvm.ptr<6>, i32, i32, i32) -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
%a = llvm.extractvalue %pair[0] : !llvm.struct<(vector<64xf32>, vector<64xf32>)>
%b = llvm.extractvalue %pair[1] : !llvm.struct<(vector<64xf32>, vector<64xf32>)>
%sum = "hivm_regbaseintrins.intr.hivm.vadd.x"(%a, %b, %mask) : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>
'''
    program=lower(text)
    assert program.body[0].op == 'VLDS'
    assert program.body[0].config['catalog_mode'] == 'DINTLV_B32'
    assert program.body[0].src == ['%ptr']
    assert program.body[0].dst == ['%pair#0','%pair#1']
    assert program.body[1].src[:2] == program.body[0].dst


def test_explicit_memref_pitch_is_used_by_metadata_extraction():
    lines='''
%base, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %arg0 : memref<8x64xf32, strided<[80, 1]>, #hivm.address_space<ub>> -> memref<f32, #hivm.address_space<ub>>, index, index, index, index, index
%view = memref.reinterpret_cast %base to offset: [%strides#0], sizes: [64], strides: [1] : memref<f32, #hivm.address_space<ub>> to memref<64xf32, #hivm.address_space<ub>>
%d = builtin.unrealized_conversion_cast %view : memref<64xf32, #hivm.address_space<ub>> to !llvm.struct<(ptr<6>, ptr<6>, i64)>
%aligned = llvm.extractvalue %d[1] : !llvm.struct<(ptr<6>, ptr<6>, i64)>
%off = llvm.extractvalue %d[2] : !llvm.struct<(ptr<6>, ptr<6>, i64)>
%p = llvm.getelementptr %aligned[%off] : (!llvm.ptr<6>, i64) -> !llvm.ptr<6>, f32
'''.strip().splitlines()
    d=vector_pointer_descriptors(lines)
    assert d['%p'] == {'root':'%arg0','byte_offset':320}


def test_missing_catalog_opcode_reaches_backend_default_timing(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    import core.backend.vf_costmodel.vf_program as adapter
    from vfsimulator import VfSimProgram, VfSimInst, VfSimValue
    from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG

    program = VfSimProgram(
        body=[VfSimInst("VDUP", src=["s"], dst=["x"], form="fp32"),
              VfSimInst("VSQRT", src=["x"], dst=["y"], form="fp32")],
        values={"s": VfSimValue("s", "Scalar", "fp32"),
                "x": VfSimValue("x", "Register", "fp32", (64,)),
                "y": VfSimValue("y", "Register", "fp32", (64,))},
        config={"source_op": "hivm.vector_function"},
    )
    monkeypatch.setattr(adapter, "vf_ir_to_vfsim_program", lambda segment: program)
    result = adapter.predict_vf_latency(
        SimpleNamespace(body=[object()], attrs={}), SimpleNamespace(clock_freq=1650),
        out_dir=tmp_path,
    )
    assert result.cycles > 2  # Backend timing, not the two-instruction estimate.
    assert result.latency == pytest.approx(result.cycles / 1650)
    if DEFAULT_INSTRUCTION_CATALOG.lookup("VSQRT") is None:
        warnings = json.loads((tmp_path / "model_warnings.json").read_text())
        assert any(w["kind"] == "unsupported_isa_op" and w["op"] == "VSQRT"
                   for w in warnings["instruction_fallback_warnings"])


def test_missing_catalog_opcode_does_not_hide_unproduced_data():
    from types import SimpleNamespace
    program = lower('%x = "hivm_regbaseintrins.intr.hivm.vadd.x"(%missing, %missing, %mask) : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>')
    program.body[0].op = "UNRECOGNIZED_DATA_OP"
    with pytest.raises(ValueError, match="no producer for %missing"):
        _validate_hivm_dataflow(program)
