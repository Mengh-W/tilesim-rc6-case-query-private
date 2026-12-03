from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import CostModelSuite, L2CachePolicy
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.matmul_l0 import EngMatmulL0
from ops.eng.matmul_l0.a5 import replay_mat_mul_v3_a5_tiling


TARGET = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=32, aiv_core_num=64)


@pytest.mark.parametrize(
    "k,cores,force_empty",
    [(16384, 28, False), (8192, 32, False), (272, 28, False), (16, 28, True)],
)
def test_k_partition_and_tail_requests(monkeypatch, k, cores, force_empty):
    """Fixed BF16 128x128, A5 costs, cache off; vary K/core partition only.

    Native Stream-K tail and full-block controls plus synthetic K-tail/empty split
    check. Capture real cost requests; no fitted timing or mocked durations.
    """
    import math
    from dataclasses import replace
    from core.common.backend_config import L2CachePolicy
    from core.common.entity import MemLoc
    from core.common.tile_op_enum import TileOpCode
    from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
    from ops.eng.matmul_l0.a5.operator import EngMatmulL0A5

    op = EngMatmulL0A5(
        OperatorInput(
            target=BuiltinHardwareTarget(
                ArchName.N950PR_9599, aic_core_num=cores, aiv_core_num=2 * cores
            ),
            input_dict={"shapes": [[128, k], [128, k]]},
            param=OperatorExtraParam(l2_cache=L2CachePolicy("off")),
        )
    )
    if force_empty:
        t = replace(
            op.tiling, kernel_model="STREAM_K", split_k=cores, used_core_num=cores
        )
        monkeypatch.setattr(EngMatmulL0A5, "tiling", property(lambda self: t))
    elif k == 272:
        t = replace(
            op.tiling,
            base_m=128,
            base_n=128,
            base_k=64,
            step_k=4,
            k_l1=256,
            m_tiles=1,
            n_tiles=1,
            used_core_num=1,
        )
        monkeypatch.setattr(EngMatmulL0A5, "tiling", property(lambda self: t))
    t = op.tiling
    length = math.ceil(k / t.split_k)
    assert op._dynamic_shape_assign()["K_PER_SPLIT"] == length
    requests = []
    predict = MirCostModelDurationProvider._predict_with_selection

    def capture(self, tile_op, event):
        if tile_op.opcode is TileOpCode.MMAD:
            a = next(x for x in tile_op.i_operand if x.buffer_type is MemLoc.L0A)
            requests.append(tuple(a.shape))
        return predict(self, tile_op, event)

    monkeypatch.setattr(
        MirCostModelDurationProvider, "_predict_with_selection", capture
    )
    result = op.run()
    parts = [min(length, k - start) for start in range(0, k, length)]
    expected = [
        min(t.base_k, min(t.k_l1, p - k1) - k0)
        for p in parts
        for k1 in range(0, p, t.k_l1)
        for k0 in range(0, min(t.k_l1, p - k1), t.base_k)
    ]
    assert set(requests) == {(t.base_m, tail) for tail in expected}
    assert (
        result.tuning_result["event_summary"]["op_counts"]["mmad"]
        == len(expected) * t.m_tiles * t.n_tiles
    )
    assert result.data_transfer["GM_2_L1"] == 128 * k * 2 * (t.m_tiles + t.n_tiles)
    assert result.data_transfer["L0C_2_GM"] == len(parts) * 128 * 128 * 2
    assert result._diagnostics["costmodel"]["fallbacks"] == []


def _operator(x1=(513, 128), x2=(128, 128), **attrs):
    data = {"shapes": [list(x1), list(x2)], **attrs}
    return EngMatmulL0(
        OperatorInput(
            target=TARGET,
            input_dict=data,
            param=OperatorExtraParam(l2_cache=L2CachePolicy("off")),
        )
    )


def test_a5_matmul_v3_selects_asc_micro_api_and_source_tn_contract():
    op = _operator()
    op._input_check()
    assert op.costmodel_selection.suite is CostModelSuite.ASCEND_C_API
    assert op.branch_summary()["branch_id"] == "bf16_nd_nd_tn_no_bias"
    assert op.branch_summary()["logical_shape"] == {"m": 513, "n": 128, "k": 128}


def test_supplied_stream_k_shape_replays_priority_before_basic_aswt():
    tiling = replay_mat_mul_v3_a5_tiling(2048, 4, 16384, 32)
    assert tiling.strategy == "BASIC_STREAM_K"
    assert tiling.kernel_model == "STREAM_K"
    assert tiling.split_k == 4
    assert tiling.used_core_num == 32


def test_supplied_skinny_shapes_replay_a_and_b_full_load():
    assert replay_mat_mul_v3_a5_tiling(1, 129280, 4096, 32).full_load == "A_FULL_LOAD"
    assert replay_mat_mul_v3_a5_tiling(131072, 128, 128, 32).full_load == "B_FULL_LOAD"


@pytest.mark.parametrize(
    ("attrs", "message"),
    [
        ({"transpose_x2": False}, "transpose_x2=true"),
        ({"input_dtype": "FP16"}, "BF16"),
        ({"has_bias": True}, "bias"),
        ({"shapes": [[32, 15], [64, 15]]}, "divisible by 16"),
    ],
)
def test_a5_model_rejects_unmodeled_contracts(attrs, message):
    with pytest.raises(ValueError, match=message):
        _operator(**attrs)._input_check()


def test_small_end_to_end_run_has_no_fallbacks_or_placeholders():
    result = _operator().run()
    assert result.latency > 0
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert result._diagnostics["costmodel"]["placeholders"] == []
    assert result.tuning_result["event_summary"]["op_counts"]["load_data"] > 0
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] > 0


@pytest.mark.parametrize(
    ("arch", "dtype", "x2", "transpose_x2", "module"),
    [
        (ArchName.N910B1, "FP16", [64, 32], False, "ops.eng.matmul_l0.a2a3.operator"),
        (ArchName.N950PR_9599, "BF16", [32, 64], True, "ops.eng.matmul_l0.a5.operator"),
    ],
)
def test_registry_dispatches_matmul_formal_inputs_by_architecture(
    arch, dtype, x2, transpose_x2, module,
):
    from core.common.entity import BackendType, OpType
    from core.common.op_registry import init_registry, op_registry

    init_registry()
    handler = op_registry.get_handler(OpType.MatMul, BackendType.ENG)
    inputs = handler.op_input_convert(
        {
            "target": BuiltinHardwareTarget(arch, aic_core_num=2),
            "input_shapes": [[32, 64], x2],
            "output_shapes": [[32, 32]],
            "input_dtypes": [dtype, dtype],
            "output_dtypes": [dtype],
            "extra_param": {
                "l2_cache": L2CachePolicy("off"),
                "transpose_x2": transpose_x2,
                "tuning_candidates": [{"tm": 32, "tn": 32, "tk1": 64, "tk0": 64}],
            },
        }
    )
    op = handler(inputs)
    assert type(op).__module__ == module
    op._input_check()
    assert op.run().latency > 0


@pytest.mark.parametrize("k,step", [(64, 1), (192, 1), (272, 3), (576, 3), (1024, 4)])
def test_input_pingpong_work_and_storage_dependencies(k, step):
    """Synthetic BF16 32x48, one core, fixed blocks 32x48x64; vary K/step.

    Fixed durations (MTE2=5, MTE1=3, Cube=10) isolate dependency behavior,
    not hardware calibration. Only buffer count differs between paired runs.
    Check tail, odd-step L0 phase, overlap and safe slot reuse.
    """
    from collections import Counter
    from core.common.entity import CoreUnit
    from core.frontend.dsl.ast_to_mir import dsl_to_mir
    from core.backend.planning import DefaultExecutionPlanner
    from core.backend.evaluation.duration_provider import DurationResult
    from core.backend.evaluation.evaluator import EventEvaluator
    from ops.eng.matmul_l0.a5.dsl import mat_mul_v3_bf16_tn

    class FixedDuration:
        def estimate(self, event):
            return DurationResult(
                latency={
                    CoreUnit.AIC_MTE2: 5,
                    CoreUnit.AIC_MTE1: 3,
                    CoreUnit.CUBE: 10,
                }.get(event.resource.unit, 1)
            )

    def run(slots):
        shape = dict(
            M=32,
            N=48,
            K=k,
            BASE_M=32,
            BASE_N=48,
            BASE_K=64,
            K_L1=64 * step,
            M_TILES=1,
            N_TILES=1,
            K_L1_TILES=(k + 64 * step - 1) // (64 * step),
            K_L0_PER_L1=step,
            SPLIT_K=1,
            K_PER_SPLIT=k,
            L1_BUFFERS=slots,
            L0_BUFFERS=slots,
        )
        f = dsl_to_mir(mat_mul_v3_bf16_tn, shape).funcs[0]
        plan = DefaultExecutionPlanner(
            cv_group_num=1, aiv_lanes_per_group=2
        ).build_func(f)
        return EventEvaluator(
            cv_group_num=1,
            aiv_lanes_per_group=2,
            execution_plan=plan,
            duration_provider=FixedDuration(),
            retain_events=True,
        ).run_func(f)

    single, double = run(1), run(2)

    def work(r):
        return Counter(
            (
                e.op_code.value,
                tuple((str(x.mem_loc), tuple(x.sizes)) for x in e.reads),
                tuple((str(x.mem_loc), tuple(x.sizes)) for x in e.writes),
            )
            for e in r.events
        )

    assert work(single) == work(double)
    assert max(t.end for t in double.timings.values()) <= max(
        t.end for t in single.timings.values()
    )
    cubes = [e for e in double.events if e.resource.unit == CoreUnit.CUBE]
    loads = [e for e in double.events if e.resource.unit == CoreUnit.AIC_MTE1]
    assert len(cubes) == (k + 63) // 64
    for i, c in enumerate(cubes):
        a = next(r for r in c.reads if r.mem_loc.value == "L0A")
        assert a.offsets[0] == (i % 2) * 32
    if len(cubes) > 1:
        assert double.timings[loads[2].id].start < double.timings[cubes[0].id].end
    # Every write to a reused slot waits for all earlier reads of that region.
    for i, e in enumerate(double.events):
        for w in e.writes:
            if w.mem_loc.value not in {"L1", "L0A", "L0B"}:
                continue
            for prev in double.events[:i]:
                if any(
                    r.base == w.base
                    and all(
                        a < b + d and b < a + c
                        for a, c, b, d in zip(r.offsets, r.sizes, w.offsets, w.sizes)
                    )
                    for r in prev.reads
                ):
                    assert (
                        double.timings[e.id].start + 1e-12
                        >= double.timings[prev.id].end
                    )
