"""End-to-end API selection, source task boundaries, tails and physical bytes."""
from collections import Counter
import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import OpType
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam
from ops.eng.ffn.a2a3_ascend_c import EngFfnAscendC
from ops.eng.layer_norm_v4.a2a3_ascend_c import EngLayerNormV4AscendC


def make(cls, **shape):
    return cls(OperatorInput(target=BuiltinHardwareTarget(ArchName.N910B1), input_dict=shape, param=OperatorExtraParam()))


@pytest.fixture(scope="module")
def ffn():
    op = make(EngFfnAscendC, m=129, hidden=1024, intermediate=4096)
    return op, op.run()


def test_ffn_api_selection_and_global_sync(ffn):
    op, result = ffn
    assert op.costmodel_selection.fallback_suite is None
    assert result.latency > 0
    assert not any((e.get("costmodel") or {}).get("fallback") for e in result.trace)
    writes = [e for e in result.trace if e["task_id"] == "activation" and "UB_2_GM" in e["data_transfer"]]
    reads = [e for e in result.trace if e["task_id"] == "matmul2" and "GM_2_L1" in e["data_transfer"]]
    assert min(e["start"] for e in reads) >= max(e["end"] for e in writes) - 1e-9
    assert result.data_transfer["L0C_2_GM"] == 129 * (4096 + 1024) * 2
    assert result.data_transfer["GM_2_UB"] == result.data_transfer["UB_2_GM"] == 129 * 4096 * 2
    assert {e["lane"] for e in result.trace if e["task_id"] == "activation"} == {0}
    assert any(e["op"] == "Gelu" for e in result.trace)


@pytest.mark.parametrize("rows,cols", [(32, 1024), (49, 1024), (49, 4096)])
def test_layernorm_scalar_counts_tail_and_bytes(rows, cols):
    op = make(EngLayerNormV4AscendC, rows=rows, cols=cols)
    result = op.run()
    counts = Counter(e["op"] for e in result.trace)
    assert counts["reduce_sum"] == counts["GetAccVal"] == counts["SetValue"] == rows * 2
    assert counts["scalar_aiv"] == rows * 4
    assert counts["sqrt"] == counts["div"] == 0
    t = op.tiling_summary
    tiles = rows // t["n_row"] + bool(t["tail_n_row"])
    assert result.data_transfer["GM_2_UB"] == rows * cols * 2 + tiles * cols * 4
    assert result.data_transfer["UB_2_GM"] == rows * cols * 2 + rows * 8
    if t["tail_n_row"]:
        tail = [e for e in result.trace if e["subtask_id"].startswith(f"single_read({t['num_blocks'] - 1},")]
        assert tail
        # One scalar sqrt and reciprocal for every live row; padded rows only
        # participate in the source's bulk cast/mul/muls instructions.
        assert sum(e["op"] == "scalar_aiv" for e in tail) == t["tail_n_row"] * 4
    scalars = [e for e in result.trace if e["op"] == "scalar_aiv"]
    assert Counter(e["cycles"] for e in scalars) == {1: rows, 4: rows, 19: rows, 13: rows}
    assert all(e["predecessors"] for e in scalars)
    assert result.latency > 0


@pytest.mark.parametrize("cls,shape", [
    (EngFfnAscendC, dict(m=64, hidden=1024, intermediate=4096, dtype="bf16")),
    (EngFfnAscendC, dict(m=64, hidden=1024, intermediate=4096, bias=True)),
    (EngLayerNormV4AscendC, dict(rows=32, cols=2048)),
    (EngLayerNormV4AscendC, dict(rows=32, cols=1024, dtype="fp32")),
])
def test_other_source_branches_fail_explicitly(cls, shape):
    with pytest.raises(ValueError):
        make(cls, **shape).run()


def test_new_operator_names_are_distinct():
    assert OpType.from_str("ffn_ascend_c") is OpType.FfnAscendC
    assert OpType.from_str("layer_norm_v4_ascend_c") is OpType.LayerNormV4AscendC
    assert OpType.from_str("LayerNormV4") is OpType.LayerNorm


def test_ffn_contiguous_activation():
    op = make(EngFfnAscendC, m=17, hidden=1024, intermediate=256)
    t = op.tiling_summary
    assert t["contiguous_activation"] and not t["shift_mm2_tail"]
    result = op.run()
    assert result.data_transfer["L0C_2_GM"] == 17 * (256 + 1024) * 2
    assert result.data_transfer["GM_2_UB"] == 17 * 256 * 2
    assert result.data_transfer["UB_2_GM"] == 17 * 256 * 2
    assert t["launch_aic"] == t["launch_aiv"] == 24


@pytest.mark.parametrize("hidden,readers", [(256, 1), (512, 2)])
def test_ffn_activation_reader_count(hidden, readers):
    result = make(EngFfnAscendC, m=16, hidden=hidden, intermediate=256).run()
    tasks = {e["subtask_id"] for e in result.trace if e["task_id"] == "matmul2"}
    assert len(tasks) == readers
    assert result.data_transfer["L0C_2_GM"] == 16 * (256 + hidden) * 2


def test_ffn_shifted_tail_is_an_explicit_scope_boundary():
    op = make(EngFfnAscendC, m=17, hidden=6400, intermediate=256)
    assert op.tiling_summary["shift_mm2_tail"]
    with pytest.raises(NotImplementedError, match="overlapping tail writes"):
        op.run()
