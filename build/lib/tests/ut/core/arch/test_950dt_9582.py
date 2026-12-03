from dataclasses import replace
import pytest
import yaml
from pathlib import Path
from core.arch import load_arch_config, ArchName
from core.arch.performance.bandwidth import BandwidthRequest
from core.common.entity import CoreType, MemLoc

BASE=Path(__file__).resolve().parents[4]/'core/config/arc_config'


def test_dt9582_hardware_and_bandwidth_scaling():
    pr=load_arch_config('950PR_9579').performance
    dt=load_arch_config(ArchName.N950DT_9582).performance
    spec=yaml.safe_load((BASE/'950DT_9582/950DT_9582.yaml').read_text())
    assert spec['core_config']['cube_core_num']==32
    assert spec['core_config']['vec_core_num']==64
    assert spec['share_mem']['GM']==96*1024*1024
    paths=yaml.safe_load((BASE/'950PR_9579/performance_950PR_9579.yaml').read_text())['bandwidth']['paths']
    for path, cfg in paths.items():
        # DT retains the September store calibration; PR UB->GM was independently
        # remeasured in October. Its frozen DT anchors are checked below.
        if path == "UB->GM":
            continue
        src,dst=path.split('->');scale=2.5 if 'GM' in (src,dst) else 1
        cube=any(t in path for t in ('L1','L0'))
        for instruction in [None,*cfg.get('instructions',{})]:
            for n in ([1,2,14,28] if cube else [1,2,3,28,56]):
                for d in [128,1024,4096,5120,65536,212992]:
                    req=BandwidthRequest(1,d,MemLoc(src),MemLoc(dst),CoreType.AIC if cube else CoreType.AIV,n,instruction=instruction)
                    a,b=pr.predict_bandwidth(req),dt.predict_bandwidth(req)
                    assert b.bandwidth==pytest.approx(a.bandwidth*scale)
                    assert b.latency==pytest.approx(a.latency/scale)
            highest=28 if cube else 56;extra=32 if cube else 64
            req=BandwidthRequest(1,65536,MemLoc(src),MemLoc(dst),CoreType.AIC if cube else CoreType.AIV,extra,instruction=instruction)
            assert dt.predict_bandwidth(req).bandwidth>0


def test_dt9582_read_hit_endpoint_not_scaled():
    pr=load_arch_config('950PR_9579').performance
    dt=load_arch_config('950DT_9582').performance
    req=BandwidthRequest(1,65536,MemLoc.GM,MemLoc.UB,CoreType.AIV,28)
    miss=pr.predict_bandwidth(req).bandwidth*2.5
    hit=pr.predict_bandwidth(replace(req,src_mem=MemLoc.L2)).bandwidth
    assert dt.predict_bandwidth(replace(req,l2_hit_probability=.5)).bandwidth==pytest.approx(1/(.5/hit+.5/miss))


@pytest.mark.parametrize(
    "n,total_gbps",
    [
        (1, 92.8374675912888),
        (2, 182.35398022165256),
        (28, 2358.7593661663977),
        (56, 3371.616662213696),
    ],
)
def test_dt_store_keeps_its_september_calibration(n, total_gbps):
    """A PR-only remeasurement must not silently retune the separate DT profile."""
    perf = load_arch_config(ArchName.N950DT_9582).performance
    req = BandwidthRequest(1, 32768, MemLoc.UB, MemLoc.GM, CoreType.AIV, n)
    assert perf.predict_bandwidth(req).bandwidth / 1000 == pytest.approx(
        total_gbps, rel=1e-12
    )
