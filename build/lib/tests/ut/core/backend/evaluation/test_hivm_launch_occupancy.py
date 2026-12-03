from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTask, SubTaskGraph


def _subtask(core_type: str, **task_attrs) -> SubTask:
    return SubTask(
        id=f"{core_type.lower()}()",
        task_name=f"{core_type.lower()}_task",
        index=(),
        index_env={},
        core_type=core_type,
        cv_group=0,
        lane=0 if core_type == "AIV" else None,
        body=[],
        task_attrs=task_attrs,
    )


def test_profiler_launch_counts_override_representative_hivm_graph():
    graph = SubTaskGraph(subtasks=[
        _subtask("AIC", launch_aic_core_count=28, launch_aiv_core_count=56),
        _subtask("AIV", launch_aic_core_count=28, launch_aiv_core_count=56),
    ], channels={})
    evaluator = EventEvaluator(cv_group_num=28, aiv_lanes_per_group=2)

    evaluator._set_active_core_counts(graph)

    assert evaluator._active_aic_core_count == 28
    assert evaluator._active_aiv_core_count == 56


def test_logical_blocks_infer_a5_mixed_vector_lanes_without_profiler_data():
    graph = SubTaskGraph(subtasks=[
        _subtask("AIC", logical_block_num=28),
        _subtask("AIV", logical_block_num=28, uses_sub_block_idx=True),
    ], channels={})
    evaluator = EventEvaluator(cv_group_num=28, aiv_lanes_per_group=2)

    evaluator._set_active_core_counts(graph)

    assert evaluator._active_aic_core_count == 28
    assert evaluator._active_aiv_core_count == 56


def test_launch_counts_are_clamped_to_configured_hardware():
    graph = SubTaskGraph(subtasks=[
        _subtask("AIV", launch_aic_core_count=99, launch_aiv_core_count=99),
    ], channels={})
    evaluator = EventEvaluator(cv_group_num=28, aiv_lanes_per_group=2)

    evaluator._set_active_core_counts(graph)

    assert evaluator._active_aic_core_count == 28
    assert evaluator._active_aiv_core_count == 56
