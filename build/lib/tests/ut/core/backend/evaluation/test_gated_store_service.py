"""Controlled synthetic three-store pipeline regression; no hardware fitting."""

from dataclasses import replace
import pytest
from core.arch.performance import ConfiguredBandwidthPredictor
from core.common.entity import MemLoc
from core.frontend.ir.mir.event_view import PredecessorKind
from tests.ut.core.backend.evaluation.test_shared_hbm import transfer, compute, constant_path
from tests.ut.core.backend.evaluation.test_fullcore_hbm import run, placed
from tests.ut.core.backend.evaluation.test_store_path_curves import provider
from tests.ut.core.backend.evaluation.test_write_split import audit


def test_gated_hit_delay_is_not_serialized_as_write_service():
    from core.arch.performance.bandwidth import BandwidthRequest
    from core.common.entity import CoreType
    from tests.ut.core.arch.test_gated_copy_service import gated

    p = provider()
    curves = ConfiguredBandwidthPredictor(
        dict(
            paths={
                "UB->GM": constant_path(20),
                "UB->L2": gated(100),
            }
        )
    )
    p.arc_config.performance.predict_bandwidth_many = curves.predict_many
    writes = [placed(transfer(i, "write", 1280), 0) for i in range(3)]
    consumer = placed(compute(3, 1), 0)
    consumer.add_predecessor(2, PredecessorKind.SYNC, "all writes complete")
    s = run(writes + [consumer], p)
    hit = BandwidthRequest(1, 640, MemLoc.UB, MemLoc.L2, CoreType.AIV)
    miss = replace(hit, dst_mem=MemLoc.GM)
    first = max(curves.predict(hit).latency, curves.predict(miss).latency)
    service = max(640 / 100000, 640 / 20000)
    for i in range(3):
        assert s._timings[i].end == pytest.approx(first + i * service)
    assert s._timings[3].start == pytest.approx(s._timings[2].end)
    audit(s)
