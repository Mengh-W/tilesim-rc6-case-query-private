"""Two slots, fixed extents: bound VF-local loops without dropping hazards."""

import ast
import pytest
from core.backend.evaluation.vf_region_bounds import bound_vf_region
from core.frontend.ir.mir.effects import TensorRegion
from core.common.entity import MemLoc


def resolve_with(**values):
    def resolve(expression):
        try:
            return eval(str(expression), {"__builtins__": {}}, values)
        except (NameError, TypeError, SyntaxError):
            return expression

    return resolve


def region(offset="base + row", size=1, contexts=None):
    return TensorRegion(
        "buffer",
        (offset,),
        (size,),
        MemLoc.UB,
        "float32",
        attrs={"vf_loop_contexts": contexts or [[("row", 3)]]},
    )


def test_vf_row_shadows_outer_task_index_and_stays_inside_slot():
    assert bound_vf_region(region(), resolve_with(base=7, row=99)) == ((7,), (3,))
    assert bound_vf_region(region(), resolve_with(base=0)) == ((0,), (3,))


def test_nested_and_negative_stride_enclose_all_accesses():
    r = region("i * 8 + j * 2", 2, [[("i", 4), ("j", 3)]])
    assert bound_vf_region(r, resolve_with()) == ((0,), (30,))
    assert bound_vf_region(region("16 - row * 2", 2), resolve_with()) == ((12,), (6,))


def test_tail_extent_and_context_union():
    r = region(contexts=[[("row", "tail")], [("row", 4)]])
    assert bound_vf_region(r, resolve_with(base=14, tail=2)) == ((14,), (4,))


@pytest.mark.parametrize(
    "r",
    [
        region("row ** 2"),
        region("unknown + row"),
        region(contexts=[[("row", 0)]]),
        region(size=-1),
    ],
)
def test_unresolved_or_unsupported_bounds_keep_conservative_dependency(r):
    assert bound_vf_region(r, resolve_with(base=0)) is None


def test_default_is_unchanged():
    r = TensorRegion("buffer", ("row",), (1,), MemLoc.UB, "float32")
    assert bound_vf_region(r, resolve_with()) is None


def test_irrelevant_nested_loop_does_not_block_row_bounds():
    r = region(contexts=[[("row", 3), ("colLoop", "unbound_vf_constant")]])
    assert bound_vf_region(r, resolve_with(base=7)) == ((7,), (3,))


@pytest.mark.parametrize("offset,count,expected", [
    ("row % 2", 2, ((0,), (2,))),
    ("(row + 3) % 8", 2, ((3,), (2,))),
    ("(row + 3) % 4", 3, ((0,), (4,))),
    ("(row - 3) % 4", 2, ((1,), (2,))),
    ("(row - 1) % 4", 2, ((0,), (4,))),
    ("row % PIPE_CAP", 5, ((0,), (3,))),
])
def test_positive_modulo_bounds(offset, count, expected):
    assert bound_vf_region(region(offset, contexts=[[("row", count)]]),
                           resolve_with(PIPE_CAP=3)) == expected


@pytest.mark.parametrize("divisor", [0, -2, "unknown", "row"])
def test_invalid_or_variable_modulo_keeps_conservative_region(divisor):
    assert bound_vf_region(region(f"row % {divisor}"), resolve_with()) is None
