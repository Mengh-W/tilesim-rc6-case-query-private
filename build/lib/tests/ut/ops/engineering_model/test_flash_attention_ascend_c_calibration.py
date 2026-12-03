"""FA API integration across dynamic row/K tails and dtype selection."""
import ast
from collections import defaultdict
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput, OutputOptions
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
    score_transfers = [r['data_transfer'] for r in transfers if r['workspace'] == 'fa_mm1_stage1']
    for path, width in (('L0C_2_GM', 4), ('GM_2_UB', 4), ('UB_2_GM', 2), ('GM_2_L1', 2)):
        assert sum(t.get(path, 0) for t in score_transfers) == 68 * 1104 * width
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

@pytest.fixture(scope="module")
def ping_pong_result():
    op = EngFlashAttentionAscendC(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1, aiv_core_num=2),
        input_dict=dict(b=1, n=1, s1=129, s2=3072, d=64, dtype="fp16"),
        param=OperatorExtraParam(output=OutputOptions(retain_debug_timeline=True))))
    return op.run()


def test_l1_pair_releases_after_both_queries_and_tail_releases_once(ping_pong_result):
    result = ping_pong_result
    actions = result.tuning_result["channel_actions"]
    for operand, reader_task in (("k", "bmm1_qk"), ("v", "bmm2_pv")):
        grouped = defaultdict(list)
        for action in actions:
            if action["channel"] == f"{operand}_cache_pipe":
                grouped[action["token"]].append(action)
        assert set(grouped) == {0, 1, 2, 6, 7, 8}
        for token, events in grouped.items():
            assert [e["action"] for e in events].count("push") == 1
            pops = [e for e in events if e["action"] == "pop"]
            assert {e["consumer"] for e in pops} == ({0, 1} if token < 3 else {0})
            assert [e["released"] for e in pops] == [False] * (len(pops) - 1) + [True]

        # The pair and the tail use the same slots. Each overwrite must wait
        # for all the consumers of the previous K/V tile in that slot.
        workspace = f"fa_{operand}_l1"
        by_slot = defaultdict(list)
        for event in result.trace:
            if event["workspace"] == workspace and event["task_id"] == f"load_{operand}_pair":
                by_slot[event["workspace_slot"]].append(event)
        for writes in by_slot.values():
            writes.sort(key=lambda e: e["start"])
            for old, new in zip(writes, writes[1:]):
                _, _, qb, kb = ast.literal_eval(old["subtask_id"].removeprefix(old["task_id"]))
                for q in ((0, 1) if qb == 0 else (2,)):
                    reads = [e for e in result.trace if e["workspace"] == workspace
                             and e["subtask_id"] == f"{reader_task}(0, 0, {q}, {kb})"]
                    assert reads
                    assert max(e["end"] for e in reads) <= new["start"]


def test_fixed_slot_order_finishes_seven_query_blocks_on_one_cv_group():
    op = EngFlashAttentionAscendC(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1, aiv_core_num=2),
        input_dict=dict(b=1, n=1, s1=448, s2=3072, d=128, dtype="fp16"),
        param=OperatorExtraParam()))
    schedule = op.run().tuning_result["schedule"]["subtask_order"]
    assert len(schedule) == len(set(schedule)) == 126


def test_score_slot_reuse_waits_for_last_p_read(ping_pong_result):
    tiles = defaultdict(list)
    for event in ping_pong_result.trace:
        if event["workspace"] == "fa_mm1_stage1" and event["task_id"] in ("bmm1_qk", "bmm2_pv"):
            tile = ast.literal_eval(event["subtask_id"].removeprefix(event["task_id"]))
            tiles[tile].append(event)
    by_slot = defaultdict(list)
    for events in tiles.values():
        first_write = min((e for e in events if "L0C_2_GM" in e["data_transfer"]), key=lambda e: e["start"])
        last_read = max((e for e in events if "GM_2_L1" in e["data_transfer"]), key=lambda e: e["end"])
        assert first_write["workspace_slot"] == last_read["workspace_slot"]
        by_slot[first_write["workspace_slot"]].append((first_write, last_read))
    assert sum(len(uses) - 1 for uses in by_slot.values()) == 5
    assert any(
        write_a["start"] < read_b["end"] and write_b["start"] < read_a["end"]
        for write_a, read_a in by_slot[0] for write_b, read_b in by_slot[1]
    )
    for uses in by_slot.values():
        uses.sort(key=lambda pair: pair[0]["start"])
        for (_, old_read), (next_write, _) in zip(uses, uses[1:]):
            assert old_read["end"] <= next_write["start"]
            assert old_read["event_id"] in {p["event_id"] for p in next_write["predecessors"] if p["kind"] == "sync"}
