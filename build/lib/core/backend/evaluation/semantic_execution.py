"""Analysis-only scalar/control execution, without scheduling tensor operations.

The caller supplies an already sliced task graph. Each iterator yields live
(task, op, env) state; consume env before advancing to the next operation.
"""
from collections.abc import Mapping
from copy import copy

from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.hivm_shared_state import iter_memory_ops


class _NumericNamespace(Mapping):
    """Lazy numeric overlay with exact legacy resolution for string bindings."""
    def __init__(self, env, static, string_keys, original):
        self.env, self.static = env, static
        self.string_keys, self.original = string_keys, original

    def __getitem__(self, key):
        if key in ('T', 'ceildiv', 'min', 'max'):
            return self.static[key]
        try:
            value = self.env[key]
        except KeyError:
            if key in self.string_keys:
                return self.original(self.env)[key]
            return self.static[key]
        if isinstance(value, str):
            return self.original(self.env)[key]
        return value

    def __iter__(self):
        return iter(dict.fromkeys((*self.static, *self.env)))

    def __len__(self):
        return len(set(self.static) | set(self.env))


def _install_numeric_namespace(evaluator):
    original = evaluator._eval_namespace
    strings = {key for key, value in evaluator.symbols.values.items() if isinstance(value, str)}
    static = evaluator._static_ns
    evaluator._eval_namespace = lambda env: _NumericNamespace(env, static, strings, original)



class SemanticExecution:
    """Own interpreter initialization and independent/cooperative dispatch.

    A template preserves evaluator configuration for L2 geometry extraction;
    runtime caches and counters are reset independently from the original.
    checkpoint is a budget callback invoked by the MIR interpreter.
    """
    def __init__(self, *, symbols=None, execution_plan=None, cv_group_num=1,
                 aiv_lanes_per_group=2, checkpoint=None, template=None):
        evaluator = copy(template) if template is not None else EventEvaluator(
            cv_group_num=cv_group_num, aiv_lanes_per_group=aiv_lanes_per_group,
            symbols=symbols, execution_plan=execution_plan, retain_trace=False,
            collect_pipe_utilization=False, collect_debug_timeline=False)
        evaluator._reset_runtime_state()
        _install_numeric_namespace(evaluator)
        evaluator._execution_checkpoint = checkpoint
        self._evaluator = evaluator

    def iter_operations(self, graph, execution_plan):
        """Traverse scalar effects and preserve MIX signals/shared scalar state."""
        if graph.channels or any(graph.dependencies.values()):
            raise ValueError('Semantic traversal does not support task channels/dependencies')
        if any(t.task_attrs.get('hivm_shared_state') for t in graph.subtasks):
            yield from iter_memory_ops(self._evaluator, graph, execution_plan)
        else:
            for task in graph.subtasks:
                for op, env in self._evaluator._iter_ops(task.body, task):
                    yield task, op, env

    def event_from_op(self, op, task, env):
        """Bind geometry for a consumer; no duration model or scheduling runs."""
        return self._evaluator._event_from_op(op, task, env)

    def evaluate_dimension(self, expression, task, env):
        """Resolve a matrix/region extent using the current scalar environment."""
        return self._evaluator._eval_region_dim(expression, task, env)

    def evaluate_condition(self, expression, task, env):
        """Resolve a boolean operation attribute using the same interpreter."""
        return self._evaluator._eval_condition(expression, task, env)
