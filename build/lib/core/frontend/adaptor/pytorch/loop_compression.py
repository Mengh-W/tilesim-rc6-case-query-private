"""Automatic compression of regular Python ``range`` loops in golden models.

The PyTorch frontends normally unroll Python loops before tilesim sees the
graph.  For long recurrent goldens that makes graph extraction proportional to
the sequence length.  This module builds bounded variants of a ``forward``
method (one, two, three, and final iterations) without any operator-name
allowlist.  The pipeline can trace those O(1)-sized variants and project their
resource work to the original trip count.  Comparing the second and third
increments rejects loops whose tensor shapes grow with the induction variable.
Loops whose induction variable indexes a runtime list produced by
``Tensor.tolist()`` receive an all-iteration scalar-work check before bounded
graph tracing: those values can feed later slice/shape expressions while
remaining invisible to FX shape signatures.

This implementation is intentionally conservative.  It accepts a leaf
``for ... in range(...)`` loop, including one nested below an outer segment or
batch loop.  A nested loop is compressed only when every runtime invocation
has the same trip count, so one/two/last bounded graphs still admit a single
exact projection factor.  Unsupported source forms simply return ``None`` so
the normal full trace remains authoritative.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import inspect
from pathlib import Path
import sys
import textwrap
import types
from typing import Callable


class _LoopRangeProbe(BaseException):
    def __init__(self, value: range):
        super().__init__("tilesim loop range probe")
        self.value = value


@dataclass(frozen=True)
class AutoLoopPlan:
    loop_index: int
    source_line: int
    induction_variable: str
    trip_count: int
    invocation_count: int
    nesting_depth: int
    one_iteration_model: object
    two_iteration_model: object
    three_iteration_model: object
    last_iteration_model: object


def _source_target(model):
    """Find a source-backed forward below transparent single-child wrappers."""
    current = model
    wrappers = []
    while _forward_source(current) is None:
        try:
            children = list(current.named_children())
        except Exception:
            return None
        if len(children) != 1:
            return None
        name, child = children[0]
        wrappers.append((current, name))
        current = child

    def rewrap(inner_variant):
        value = inner_variant
        for wrapper, child_name in reversed(wrappers):
            outer = copy.copy(wrapper)
            # nn.Module keeps registered children in _modules.  Copy that map
            # so replacing the transparent child cannot mutate the caller.
            object.__setattr__(outer, "_modules", copy.copy(wrapper._modules))
            outer._modules[child_name] = value
            value = outer
        return value

    return current, rewrap


class _CandidateCollector(ast.NodeVisitor):
    """Collect leaf, structurally regular ``range`` loops at any depth."""

    def __init__(self):
        self.candidates: list[tuple[ast.For, int]] = []
        self._loop_depth = 0

    def visit_For(self, node):
        if _is_regular_range_loop(node):
            self.candidates.append((node, self._loop_depth))
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_While(self, node):
        # A surrounding while-loop makes an inner range loop non-regular for
        # this first implementation.
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1


def _is_name(node, value: str) -> bool:
    return isinstance(node, ast.Name) and node.id == value


def _contains_name(node, name: str) -> bool:
    return any(isinstance(part, ast.Name) and part.id == name for part in ast.walk(node))


def _indexes_runtime_list(
    node: ast.For, runtime_list_names: set[str], induction_variable: str,
) -> bool:
    for part in ast.walk(node):
        if not isinstance(part, ast.Subscript):
            continue
        if not (
            isinstance(part.value, ast.Name)
            and part.value.id in runtime_list_names
        ):
            continue
        if _contains_name(part.slice, induction_variable):
            return True
    return False


def _bind_tolist_source(
    target, value, sources: dict[str, str | None],
) -> None:
    """Map ``local = input.tolist()`` bindings back to forward arguments."""
    if (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        for child_target, child_value in zip(target.elts, value.elts):
            _bind_tolist_source(child_target, child_value, sources)
        return
    if not isinstance(target, ast.Name):
        return
    if not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "tolist"
        and not value.args
        and not value.keywords
    ):
        return
    sources[target.id] = (
        value.func.value.id if isinstance(value.func.value, ast.Name) else None
    )


def _runtime_list_sources(definition: ast.FunctionDef) -> dict[str, str | None]:
    sources: dict[str, str | None] = {}
    for part in ast.walk(definition):
        if isinstance(part, ast.Assign):
            for target in part.targets:
                _bind_tolist_source(target, part.value, sources)
        elif isinstance(part, ast.AnnAssign) and part.value is not None:
            _bind_tolist_source(part.target, part.value, sources)
    return sources


def _induction_offset(node, induction_variable: str) -> int | None:
    """Return the constant offset in a simple ``index +/- constant`` expr."""
    if _is_name(node, induction_variable):
        return 0
    if not isinstance(node, ast.BinOp):
        return None
    if (
        isinstance(node.op, ast.Add)
        and _is_name(node.left, induction_variable)
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, int)
    ):
        return int(node.right.value)
    if (
        isinstance(node.op, ast.Add)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.left.value, int)
        and _is_name(node.right, induction_variable)
    ):
        return int(node.left.value)
    if (
        isinstance(node.op, ast.Sub)
        and _is_name(node.left, induction_variable)
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, int)
    ):
        return -int(node.right.value)
    return None


def _runtime_list_work_is_uniform(
    definition: ast.FunctionDef,
    node: ast.For,
    loop_ranges: list[range],
    sample_inputs: list,
    sources: dict[str, str | None],
) -> bool:
    """Prove uniform work for induction-indexed ``Tensor.tolist()`` scalars.

    Each runtime list is mapped back to its forward input.  For every concrete
    induction value, compare the accessed scalar signature across all
    iterations.  Multiple accesses to one list are normalized relative to the
    first value, so uniformly shifted offsets such as ``[s, e]`` compare by
    segment length rather than absolute position.
    """
    induction_variable = node.target.id
    accesses: dict[str, set[int]] = {}
    for part in ast.walk(node):
        if not (
            isinstance(part, ast.Subscript)
            and isinstance(part.value, ast.Name)
            and part.value.id in sources
            and _contains_name(part.slice, induction_variable)
        ):
            continue
        offset = _induction_offset(part.slice, induction_variable)
        if offset is None:
            return False
        accesses.setdefault(part.value.id, set()).add(offset)
    if not accesses:
        return True

    args = list(definition.args.posonlyargs) + list(definition.args.args)
    arg_names = [arg.arg for arg in args if arg.arg != "self"]
    input_by_name = dict(zip(arg_names, sample_inputs))
    runtime_values = {}
    for local_name, source_name in sources.items():
        if (
            local_name not in accesses
            or source_name is None
            or source_name not in input_by_name
        ):
            continue
        value = input_by_name[source_name]
        try:
            runtime_values[local_name] = value.tolist()
        except Exception:
            return False
    if set(runtime_values) != set(accesses):
        return False

    reference = None
    for loop_range in loop_ranges:
        for induction_value in loop_range:
            signature = []
            for local_name in sorted(accesses):
                offsets = sorted(accesses[local_name])
                values = runtime_values[local_name]
                try:
                    selected = [values[induction_value + offset] for offset in offsets]
                except (IndexError, TypeError):
                    return False
                if len(selected) > 1 and all(
                    isinstance(value, (int, float, bool)) for value in selected
                ):
                    anchor = selected[0]
                    selected = [value - anchor for value in selected]
                signature.append((local_name, tuple(selected)))
            signature = tuple(signature)
            if reference is None:
                reference = signature
            elif signature != reference:
                return False
    return reference is not None


def _is_regular_range_loop(node: ast.For) -> bool:
    if not isinstance(node.target, ast.Name):
        return False
    if not (
        isinstance(node.iter, ast.Call)
        and _is_name(node.iter.func, "range")
        and not node.iter.keywords
        and 1 <= len(node.iter.args) <= 3
    ):
        return False

    forbidden = (ast.Break, ast.Continue, ast.Return, ast.Yield, ast.YieldFrom,
                 ast.Await, ast.Try, ast.With, ast.AsyncWith)
    for part in ast.walk(node):
        if part is not node and isinstance(part, (ast.For, ast.AsyncFor, ast.While)):
            return False
        if isinstance(part, forbidden):
            return False
        # Iteration-dependent branches can change the body periodically.  A
        # first/second/last sample cannot prove those patterns safe.
        if isinstance(part, ast.If) and _contains_name(part.test, node.target.id):
            return False
    return True


class _LoopIteratorRewriter(ast.NodeTransformer):
    def __init__(self, selected_index: int, helper_name: str):
        self.selected_index = selected_index
        self.helper_name = helper_name
        self._candidate_index = 0
        self._loop_depth = 0

    def visit_For(self, node):
        is_candidate = _is_regular_range_loop(node)
        candidate_index = self._candidate_index
        if is_candidate:
            self._candidate_index += 1
        self._loop_depth += 1
        node = self.generic_visit(node)
        self._loop_depth -= 1
        if is_candidate and candidate_index == self.selected_index:
            node.iter = ast.Call(
                func=ast.Name(id=self.helper_name, ctx=ast.Load()),
                args=[node.iter],
                keywords=[],
            )
        return node

    def visit_While(self, node):
        self._loop_depth += 1
        node = self.generic_visit(node)
        self._loop_depth -= 1
        return node


def _forward_source(model) -> tuple[Callable, str, ast.FunctionDef] | None:
    method = getattr(model, "forward", None)
    function = getattr(method, "__func__", method)
    if function is None or not inspect.isfunction(function) or function.__code__.co_freevars:
        return None
    try:
        source = textwrap.dedent(inspect.getsource(function))
        tree = ast.parse(source)
    except (OSError, IOError, TypeError, SyntaxError, IndentationError):
        # Golden modules are intentionally loaded through exec_module without
        # being installed in sys.modules, so inspect may not recover their
        # source even though the code object's filename is the real .py file.
        path = Path(function.__code__.co_filename)
        if not path.is_file():
            return None
        try:
            file_source = path.read_text(encoding="utf-8-sig")
            file_tree = ast.parse(file_source)
        except (OSError, UnicodeError, SyntaxError):
            return None
        matches = [
            node for node in ast.walk(file_tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == function.__name__
            and node.lineno == function.__code__.co_firstlineno
        ]
        if len(matches) != 1:
            return None
        segment = ast.get_source_segment(file_source, matches[0])
        if not segment:
            return None
        source = textwrap.dedent(segment)
        try:
            tree = ast.parse(source)
        except (SyntaxError, IndentationError):
            return None
    definitions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(definitions) != 1 or isinstance(definitions[0], ast.AsyncFunctionDef):
        return None
    return function, source, definitions[0]


def _compile_variant(model, selected_index: int, helper: Callable, helper_name: str):
    source_info = _forward_source(model)
    if source_info is None:
        return None
    function, source, _ = source_info
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    definition.decorator_list = []
    tree = _LoopIteratorRewriter(selected_index, helper_name).visit(tree)
    ast.fix_missing_locations(tree)

    namespace = dict(function.__globals__)
    namespace[helper_name] = helper
    # torch.export/Dynamo canonicalizes a function global through its owning
    # module (for example ``G['__import__golden_Foo'].__tilesim_select_...``).
    # Keeping the helper only in the copied exec namespace therefore works for
    # direct execution and legacy FX, but makes export guard creation fail.
    # Mirror the generated helper onto the real module when it is registered.
    owner_module = sys.modules.get(function.__module__)
    if owner_module is not None:
        setattr(owner_module, helper_name, helper)
    filename = inspect.getsourcefile(function) or function.__code__.co_filename \
        or "<tilesim-auto-loop>"
    try:
        exec(compile(tree, filename, "exec"), namespace)
    except Exception:
        return None
    rewritten = namespace.get(function.__name__)
    if rewritten is None:
        return None
    rewritten.__defaults__ = function.__defaults__
    rewritten.__kwdefaults__ = function.__kwdefaults__
    variant = copy.copy(model)
    object.__setattr__(variant, "forward", types.MethodType(rewritten, variant))
    return variant


def _probe_candidate(
    model, sample_inputs, selected_index: int, nesting_depth: int,
) -> list[range] | None:
    helper_name = f"__tilesim_probe_loop_{selected_index}"

    # Preserve the fast early-exit behavior for a top-level loop.  A nested
    # loop can be invoked once per outer segment, so its probe must finish the
    # outer loop and collect every concrete range.  Returning one iteration
    # keeps discovery bounded by the number of segments rather than tokens.
    if nesting_depth == 0:
        def probe(value):
            if not isinstance(value, range):
                raise TypeError("automatic loop compression only supports built-in range")
            raise _LoopRangeProbe(value)

        variant = _compile_variant(model, selected_index, probe, helper_name)
        if variant is None:
            return None
        try:
            variant(*sample_inputs)
        except _LoopRangeProbe as found:
            return [found.value]
        except Exception:
            return None
        return None

    ranges: list[range] = []

    def probe(value):
        if not isinstance(value, range):
            raise TypeError("automatic loop compression only supports built-in range")
        ranges.append(value)
        return value[:1]

    variant = _compile_variant(model, selected_index, probe, helper_name)
    if variant is None:
        return None
    try:
        variant(*sample_inputs)
    except Exception:
        return None
    return ranges or None


def _bounded_helper(mode: str):
    def select(value):
        if not isinstance(value, range):
            raise TypeError("automatic loop compression only supports built-in range")
        if mode == "one":
            return value[:1]
        if mode == "two":
            return value[:2]
        if mode == "three":
            return value[:3]
        if mode == "last":
            return value[-1:] if value else value
        raise ValueError(f"unknown loop selection mode: {mode}")
    return select


def discover_auto_loop(model, sample_inputs, min_trip_count: int = 16) -> AutoLoopPlan | None:
    """Return bounded variants for the first executed, profitable regular loop."""
    target = _source_target(model)
    if target is None:
        return None
    source_model, rewrap = target
    source_info = _forward_source(source_model)
    if source_info is None:
        return None
    _, _, definition = source_info
    collector = _CandidateCollector()
    collector.visit(definition)
    runtime_list_sources = _runtime_list_sources(definition)
    runtime_list_names = set(runtime_list_sources)

    for index, (node, nesting_depth) in enumerate(collector.candidates):
        loop_ranges = _probe_candidate(
            source_model, sample_inputs, index, nesting_depth,
        )
        if not loop_ranges:
            continue
        if (
            _indexes_runtime_list(
                node, runtime_list_names, node.target.id,
            )
            and not _runtime_list_work_is_uniform(
                definition, node, loop_ranges, sample_inputs,
                runtime_list_sources,
            )
        ):
            continue
        trip_counts = {len(loop_range) for loop_range in loop_ranges}
        # One scalar projection factor is exact for multiple nested
        # invocations only when every outer segment has the same length.
        if len(trip_counts) != 1:
            continue
        trip_count = next(iter(trip_counts))
        if trip_count < max(3, int(min_trip_count)):
            continue
        variants = []
        for mode in ("one", "two", "three", "last"):
            helper_name = f"__tilesim_select_loop_{index}_{mode}"
            variant = _compile_variant(
                source_model, index, _bounded_helper(mode), helper_name,
            )
            if variant is None:
                return None
            variants.append(rewrap(variant))
        return AutoLoopPlan(
            loop_index=index,
            source_line=(
                source_model.forward.__func__.__code__.co_firstlineno
                + int(getattr(node, "lineno", 1)) - 1
            ),
            induction_variable=node.target.id,
            trip_count=trip_count,
            invocation_count=len(loop_ranges),
            nesting_depth=nesting_depth,
            one_iteration_model=variants[0],
            two_iteration_model=variants[1],
            three_iteration_model=variants[2],
            last_iteration_model=variants[3],
        )
    return None


def node_signature(node) -> tuple:
    """Stable structural signature that deliberately ignores FX value names."""
    kwargs = tuple(sorted((str(key), repr(value)) for key, value in (node.kwargs or {}).items()))
    return (
        node.op,
        str(node.target or ""),
        tuple(tuple(shape) for shape in node.input_shapes),
        tuple(tuple(shape) for shape in node.output_shapes),
        tuple(str(dtype) for dtype in node.input_dtypes),
        tuple(str(dtype) for dtype in node.output_dtypes),
        kwargs,
    )


def repeated_region_is_stable(
    one_nodes, two_nodes, invocation_count: int = 1,
) -> tuple[bool, dict]:
    """Prove that the two-iteration graph only inserts repeated loop work.

    A top-level loop contributes one contiguous inserted region.  A nested
    loop invoked by an outer batch/segment loop contributes one region per
    invocation; in that case require the one-iteration graph to remain an
    ordered subsequence of the two-iteration graph.
    """
    one = [node_signature(node) for node in one_nodes]
    two = [node_signature(node) for node in two_nodes]
    if len(two) <= len(one):
        return False, {"reason": "two-iteration graph did not grow"}

    if invocation_count > 1:
        one_pos = 0
        for signature in two:
            if one_pos < len(one) and signature == one[one_pos]:
                one_pos += 1
        inserted = len(two) - len(one)
        stable = one_pos == len(one) and inserted > 0
        return stable, {
            "reason": "" if stable else (
                "nested two-iteration graph is not an insertion-only expansion"
            ),
            "common_prefix_nodes": 0,
            "common_suffix_nodes": 0,
            "body_nodes_per_iteration": inserted,
            "loop_invocation_count": invocation_count,
        }

    prefix = 0
    while prefix < len(one) and one[prefix] == two[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < len(one) - prefix
        and one[len(one) - 1 - suffix] == two[len(two) - 1 - suffix]
    ):
        suffix += 1
    inserted = len(two) - len(one)
    stable = prefix + suffix == len(one) and inserted > 0
    return stable, {
        "reason": "" if stable else "graphs are not related by one contiguous repeated region",
        "common_prefix_nodes": prefix,
        "common_suffix_nodes": suffix,
        "body_nodes_per_iteration": inserted,
    }


def _inserted_signatures(base_nodes, expanded_nodes, invocation_count: int):
    base = [node_signature(node) for node in base_nodes]
    expanded = [node_signature(node) for node in expanded_nodes]
    if len(expanded) <= len(base):
        return None

    if invocation_count > 1:
        base_pos = 0
        inserted = []
        for node, signature in zip(expanded_nodes, expanded):
            if base_pos < len(base) and signature == base[base_pos]:
                base_pos += 1
            else:
                # Concrete tensor indices change from iteration to iteration
                # and are carried in kwargs such as ``_args``.  Compare the
                # repeated body by op/shape/dtype while deliberately ignoring
                # those induction-variable literal values.
                inserted.append(node_signature(node)[:-1])
        return inserted if base_pos == len(base) and inserted else None

    prefix = 0
    while prefix < len(base) and base[prefix] == expanded[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < len(base) - prefix
        and base[len(base) - 1 - suffix] == expanded[len(expanded) - 1 - suffix]
    ):
        suffix += 1
    if prefix + suffix != len(base):
        return None
    end = len(expanded) - suffix if suffix else len(expanded)
    return [node_signature(node)[:-1] for node in expanded_nodes[prefix:end]]


def repeated_increment_is_stable(
    one_nodes, two_nodes, three_nodes, invocation_count: int = 1,
) -> bool:
    """Require the second and third bounded iterations to add the same graph.

    One-vs-two alone only proves that nodes were inserted.  It cannot detect a
    loop whose tensor shapes grow with the induction variable (for example a
    triangular solve using ``:row`` slices).  Matching the two incremental
    regions proves the projected body is structurally stationary.
    """
    second_increment = _inserted_signatures(
        one_nodes, two_nodes, invocation_count,
    )
    third_increment = _inserted_signatures(
        two_nodes, three_nodes, invocation_count,
    )
    return (
        second_increment is not None
        and second_increment == third_increment
    )
