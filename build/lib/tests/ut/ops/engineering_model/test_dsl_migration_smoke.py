from __future__ import annotations

import warnings

from scripts.validation.dsl_migration_smoke import _cases, _run_dsl


def test_engineering_dsl_migrations_run_on_dsl_event_eval():
    results = []
    for case in _cases():
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            result = _run_dsl(case)
        assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
        results.append((case.name, result.latency))

    assert {name for name, _ in results} == {
        "clip_by_value_dsl", "concat", "cumsum", "dynamic_quant", "moe_gating_topk",
        "rms_norm", "layer_norm_v3", "add_rms_norm_bias", "add_rms_norm_a5",
        "kv_rms_norm_rope_cache", "moe_init_routing", "moe_distribute_combine_dsl",
        "ascend_quant_dsl", "causal_conv1d", "fused_infer_attention",
    }
    assert all(latency > 0 for _, latency in results)
