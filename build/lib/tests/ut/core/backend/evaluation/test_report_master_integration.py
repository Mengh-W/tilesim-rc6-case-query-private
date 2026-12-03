"""Report extensions composed with upstream scalar MIR and graph profiling."""

from core.backend.evaluation.l2_shared import memory_slice
from core.frontend.ir.mir.core import IndexVar, MirOp, WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign, WhileControl
from tests.ut.core.backend.evaluation.test_shared_hbm import engine_result, many_groups


def test_shadow_slice_keeps_scalar_control_and_drops_compute():
    assign = MirOp("ts.scalar_aiv", scalar_effect=ScalarAssign("limit", 2))
    cube = MirOp("ts.gemm")
    unused = MirOp("ts.add")
    loop = WhileOp(
        IndexVar("unused"),
        0,
        0,
        body=[unused, assign, cube, cube],
        control=WhileControl((), (), 3, False, (), (), (), ()),
    )
    (sliced,) = memory_slice([loop])
    assert sliced.body == [assign]
    assert sliced.control.before_count == 1
    assert sliced.body[0].scalar_effect == ScalarAssign("limit", 2)
    assert loop.control.before_count == 3  # Input MIR remains intact.


def test_shared_hbm_retains_graph_and_l2_runtime_counters():
    """Tiny model-only transfers; shared HBM, cold 128 MiB SDCM, no hardware."""
    result = engine_result(sdcm=True, dsl=many_groups)
    profile = result._runtime_profile
    assert profile["graph_event_count"] == profile["l2_event_count"] > 0
    assert profile["graph_dependency_count"] == profile["l2_dependency_count"] > 0
    assert profile["graph_schedule_s"] == profile["l2_online_schedule_s"] > 0
