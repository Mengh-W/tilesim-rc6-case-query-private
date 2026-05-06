# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from core.common.backend_config import BackendConfig, EvalConfig, OptimConfig, EvaluationType, OptimType
from core.common.entity import DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.dsl_to_eng_sim import dsl_to_eng_sim


M, fp16, UB = T.define_symbol(3)


def vec_plain(
    src: Tensor(shape=[M], dtype=fp16, mem_loc=UB),
    dst: Tensor(shape=[M], dtype=fp16, mem_loc=UB),
):
    with T.Task(name="task0", range=[1]) as ([i]):
        T.TileOp.add(dst, src, src)


def vec_vf(
    src: Tensor(shape=[M], dtype=fp16, mem_loc=UB),
    dst: Tensor(shape=[M], dtype=fp16, mem_loc=UB),
):
    with T.Task(name="task0", range=[1]) as ([i]):
        T.TileOp.vf_begin(config={"vf_id": "seg0", "unroll": 2, "has_barrier": False})
        T.TileOp.add(dst, src, src)
        T.TileOp.vf_end()


def vec_vf_with_inner_for(
    src: Tensor(shape=[M], dtype=fp16, mem_loc=UB),
    dst: Tensor(shape=[M], dtype=fp16, mem_loc=UB),
):
    with T.Task(name="task0", range=[1]) as ([i]):
        T.TileOp.vf_begin(config={"vf_id": "seg1", "unroll": 2, "has_barrier": False})
        for j in range(2):
            T.TileOp.add(dst, src, src)
        T.TileOp.mul(dst, dst, src)
        T.TileOp.vf_end()


def _backend_config() -> BackendConfig:
    eval_cfg = EvalConfig(eval_method=EvaluationType.ENG_PIPE_BY_PREDECESSOR)
    eval_cfg.set_default_fit_param()
    return BackendConfig(
        accelerator="core/config/arc_config/davidV100/davidV100.yaml",
        aic_core_num=1,
        aiv_core_num=1,
        eval_config=eval_cfg,
        optim_config=OptimConfig(optim_method=OptimType.GENERAL_BY_SEQ_OPTIM, task_index_config={}),
    )


def test_vf_e2e_path_runs_and_not_slower_than_plain_for_simple_case():
    dynamic_shape = {
        "M": 256,
        "fp16": DType.FP16,
        "UB": MemLoc.UB,
    }

    plain = dsl_to_eng_sim(vec_plain, _backend_config(), dynamic_shape=dynamic_shape)
    vf = dsl_to_eng_sim(vec_vf, _backend_config(), dynamic_shape=dynamic_shape)

    assert plain.latency > 0
    assert vf.latency > 0
    assert vf.aiv_vec_time > 0
    # First VF implementation gives a small fusion gain for vector path.
    assert vf.latency <= plain.latency


def test_vf_e2e_with_inner_for_in_vf_runs_backend_pipeline():
    dynamic_shape = {
        "M": 256,
        "fp16": DType.FP16,
        "UB": MemLoc.UB,
    }

    vf = dsl_to_eng_sim(vec_vf_with_inner_for, _backend_config(), dynamic_shape=dynamic_shape)

    assert vf.latency > 0
    assert vf.aiv_vec_time > 0
