"""FA API integration across dynamic row/K tails and dtype selection."""
import ast
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.flash_attention.a2a3_ascend_c import EngFlashAttentionAscendC

@pytest.mark.parametrize('dtype',['fp16','bf16'])
@pytest.mark.parametrize('copy_overlap', [False, True])
def test_flash_api_tail_selection_and_complete_statistic_writes(dtype, copy_overlap):
    op=EngFlashAttentionAscendC(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B1,aic_core_num=24,aiv_core_num=48),
        input_dict=dict(b=1,n=1,s1=68,s2=1104,d=64,dtype=dtype),param=OperatorExtraParam(copy_overlap=copy_overlap)))
    result=op.run()
    assert op.costmodel_selection.fallback_suite is None
    assert not any(r['op'] == 'copy' for r in result.trace)
    transfers = [r for r in result.trace if r['op'] in {'data_copy', 'data_copy_pad', 'fixpipe', 'load_data'}]
    assert all(r['costmodel']['used_suite'] == 'ascend_c_api' and not r['costmodel']['fallback'] for r in transfers)
    assert all(r['resource'] is not None and r['data_transfer'] for r in transfers)
    flash=[r for r in result.trace if r['op']=='softmax_flash_v2']
    assert len(flash)==18
    assert {r['costmodel']['is_basic_block'] for r in flash}=={True,False}
    assert {r['costmodel']['is_update'] for r in flash}=={True,False}
    assert all(r['costmodel']['lowering_version']==2 and not r['costmodel']['normalizes_output'] for r in flash)
    assert all(r['op']!='div' for r in result.trace if r['task_id'].startswith('vec1_'))
    writes=[r for r in result.trace if r['op'] in {'data_copy', 'data_copy_pad', 'fixpipe'} and r['workspace'] in (None,'sum_state_pipe','m_state_pipe') and
            'UB_2_GM' in r['data_transfer'] and r['task_id'] in ('vec1_last','vec2_last')]
    assert sum(r['data_transfer']['UB_2_GM'] for r in writes)==68*(8*4*2+64*2)
    loads=[r for r in result.trace if r['op']=='load_data']
    expected_status = 'experimental_copy_overlap' if copy_overlap else 'steady_state_bandwidth'
    assert loads and all(r['costmodel']['model_status'] == expected_status for r in loads)
    assert all(('copy_pipeline' in r) == copy_overlap for r in loads)
    assert all(sum(r['data_transfer'].values())%512==0 for r in loads)
    fixes = [r for r in transfers if r['op'] == 'fixpipe']
    geometry = [r['costmodel']['transfer_instructions'][0] for r in fixes]
    assert {g['m_size'] for g in geometry} == {64, 4}
    assert {g['src_stride'] for g in geometry} == {64, 16}
    assert all(g['nz2nd_en'] and g['quant_pre'] == 'NoQuant' for g in geometry)
    assert sum(r['data_transfer']['L0C_2_GM'] for r in fixes) == 68 * (1104 + 2 * 64) * 4


@pytest.mark.parametrize('layout,pitch', [('BSND', 128), ('BNSD', 64)])
def test_api_copy_geometry_resolves_layout_and_k_tail(layout, pitch):
    op = EngFlashAttentionAscendC(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B1),
        input_dict=dict(b=1, n=2, s1=4, s2=1104, d=64, dtype='fp16', layout=layout),
        param=OperatorExtraParam()))
    trace = op.run().trace
    loads = [r for r in trace if r['task_id'] in ('load_k_pair', 'load_v_pair') and r['op'] == 'data_copy']
    geometry = [r['costmodel']['transfer_instructions'][0] for r in loads]
    assert {g['nValue'] for g in geometry} == {1024, 80}
    assert all(g['srcDValue'] == pitch and g['dValue'] == 64 for g in geometry)
    assert all(g['dstNzC0Stride'] == g['nValue'] and g['dstNzNStride'] == 1 for g in geometry)
    outputs = [r for r in trace if r['op'] == 'data_copy_pad']
    assert len(outputs) == 2
    assert all(r['costmodel']['transfer_instructions'][0]['dstStride'] == (pitch - 64) * 2 for r in outputs)
    assert sum(r['data_transfer']['UB_2_GM'] for r in outputs) == 2 * 4 * 64 * 2


def test_host_launch_count_distinguishes_idle_cores():
    op=EngFlashAttentionAscendC(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B1,aic_core_num=24,aiv_core_num=48),
        input_dict=dict(b=1,n=8,s1=1024,s2=2048,d=128,dtype='fp16'),param=OperatorExtraParam()))
    assert op.tiling_summary['launch_aiv']==48
    assert op.tiling_summary['active_aiv']==32
    assert op.tiling_summary['split_factor']==4


@pytest.mark.parametrize('s1,n', [(68,1),(129,2),(32,3)])
def test_l1_reuse_pairs_stop_at_head_and_core_boundaries(s1,n):
    op=EngFlashAttentionAscendC(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B1,aic_core_num=24,aiv_core_num=48),
        input_dict=dict(b=1,n=n,s1=s1,s2=2048,d=64,dtype='fp16'),param=OperatorExtraParam()))
    result=op.run()
    # Derive expected distinct K/V loads from source head/CV pairing, including
    # singleton heads/tails. No artificial copy may be charged for the alias.
    span=op.tiling_summary['split_factor']; qtiles=op.tiling_summary['q_tiles']
    pairs=sum((logical-max(logical//span*span,logical//qtiles*qtiles))%2==0
              for logical in range(n*qtiles))
    loads=[r for r in result.trace if r['task_id'] in ('load_k_pair','load_v_pair') and r['op'] in {'data_copy', 'data_copy_pad', 'fixpipe'}]
    assert sum(r['data_transfer']['GM_2_L1'] for r in loads)==pairs*2*2048*64*2
    assert len(loads)==pairs*2*2
    cache_ends={ast.literal_eval(r['subtask_id'].removeprefix('load_k_pair')):r['end']
                for r in loads if r['task_id']=='load_k_pair'}
    for row in result.trace:
        if row['task_id']=='bmm1_qk' and 'L1_2_L0B' in row['data_transfer']:
            b,head,qb,kb=ast.literal_eval(row['subtask_id'].removeprefix('bmm1_qk'))
            logical=head*qtiles+qb
            relative=logical-max(logical//span*span,head*qtiles)
            assert row['start']>=cache_ends[b,head,qb-relative%2,kb]


def test_rejects_unmodeled_nz_and_padded_k_branches():
    for s2,d in [(1104,128),(1105,64)]:
        with pytest.raises(ValueError,match='NZ/padded'):
            EngFlashAttentionAscendC(OperatorInput(target=BuiltinHardwareTarget(ArchName.N910B1),
                input_dict=dict(b=1,n=1,s1=128,s2=s2,d=d,dtype='fp16'),param=OperatorExtraParam())).run()


def test_bnsd_irregular_d64_disables_l1_reuse():
    op=EngFlashAttentionAscendC(OperatorInput(target=BuiltinHardwareTarget(ArchName.N910B1),
        input_dict=dict(b=1,n=1,s1=128,s2=1104,d=64,dtype='fp16',layout='BNSD'),param=OperatorExtraParam()))
    assert not op.tiling_summary['enable_l1_reuse']
    result=op.run()
    loads=[r for r in result.trace if r['task_id'] in ('load_k_pair','load_v_pair') and r['op'] in {'data_copy', 'data_copy_pad', 'fixpipe'}]
    assert len(loads)==2*2*2  # two query blocks, two KV tiles, K and V
    assert sum(r['data_transfer']['GM_2_L1'] for r in loads)==2*2*1104*64*2
