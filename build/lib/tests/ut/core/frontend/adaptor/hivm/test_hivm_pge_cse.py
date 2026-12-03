"""Constant predicate reuse must preserve scope, type and dynamic predicates."""
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp
from core.frontend.adaptor.hivm.vf_semantics import deduplicate_constant_pge


def pge(name, bits=32, pattern='ALL'):
    return VfInstOp(VInst.from_str(f'PSET_B{bits}'), dst=[Value(name)],
        config={'source_op':f'pge.b{bits}', 'form':f'b{bits}', 'pattern':'PAT_'+pattern})


def use(*values):
    return VfInstOp(VInst.VADD, src=list(values))


def test_equal_constants_rewire_all_consumers():
    a,b=pge('a'),pge('b')
    consumer=use(b.dst[0],b.dst[0]);body=[a,b,consumer]
    deduplicate_constant_pge(body)
    assert body==[a,consumer]
    assert consumer.src==[a.dst[0],a.dst[0]]


def test_patterns_widths_and_dynamic_predicates_are_distinct():
    body=[pge('all'),pge('one',pattern='VL1'),pge('half',bits=16),
          VfInstOp(VInst.PLT,src=[Value('count')],dst=[Value('dynamic')])]
    deduplicate_constant_pge(body)
    assert len(body)==4


def test_separate_loops_keep_separate_producers_and_counts():
    a,b,c,d,e=pge('a'),pge('b'),pge('c'),pge('d'),pge('e')
    x,y=use(c.dst[0]),use(e.dst[0])
    first=VfLoopOp(count=64,body=[b,c,x]);second=VfLoopOp(count=64,body=[d,e,y])
    body=[a,first,second]
    deduplicate_constant_pge(body)
    assert body==[a,first,second]
    assert first.body==[b,x] and second.body==[d,y]
    assert x.src==b.dst and y.src==d.dst
    assert first.count==second.count==64


def test_redefined_names_are_not_reused():
    a,b,c=pge('a'),pge('b'),pge('a',pattern='VL1')
    consumer=use(b.dst[0]);body=[a,b,c,consumer]
    deduplicate_constant_pge(body)
    assert len(body)==4 and consumer.src==b.dst


def test_parsed_hivm_reuses_predicate_and_executes(tmp_path):
    from tests.ut.core.frontend.adaptor.hivm.test_hivm_vf_alignment import lower
    from vfsimulator import predict_from_program
    program=lower('''
%c0 = arith.constant 0 : i32
%a = "hivm_regbaseintrins.intr.hivm.pge.b32"(%c0, %c0) : (i32, i32) -> vector<256xi1>
%x = "hivm_regbaseintrins.intr.hivm.vbr"(%c0) : (i32) -> vector<64xi32>
%b = "hivm_regbaseintrins.intr.hivm.pge.b32"(%c0, %c0) : (i32, i32) -> vector<256xi1>
%y = "hivm_regbaseintrins.intr.hivm.vadd.x"(%x, %x, %b) : (vector<64xi32>, vector<64xi32>, vector<256xi1>) -> vector<64xi32>
''')
    assert sum(n.op=='PSET_B32' for n in program.body)==1
    assert program.body[-1].src[-1]=='%a'
    assert predict_from_program(program,out_dir=str(tmp_path))['cycles']>0
