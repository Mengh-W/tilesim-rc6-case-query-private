import pytest

from core.backend.evaluation.dependence import verify_subtask_dag


def test_diamond_dependencies_are_preserved():
    dependencies = {"a": set(), "b": {"a"}, "c": {"a"}, "d": {"b", "c"}}
    original = {node: set(predecessors) for node, predecessors in dependencies.items()}
    verify_subtask_dag(dependencies)
    assert dependencies == original


@pytest.mark.parametrize("dependencies", [
    {"free": set(), "b": {"a"}, "a": {"b"}, "tail": {"a"}},
    {"free": set(), "b": {"missing"}, "a": {"b"}, "tail": {"a"}},
])
def test_reports_all_blocked_subtasks_in_order(dependencies):
    with pytest.raises(RuntimeError) as error:
        verify_subtask_dag(dependencies)
    assert str(error.value) == "SubTaskGraph dependencies must be a DAG; cycle candidates=['a', 'b', 'tail']"
