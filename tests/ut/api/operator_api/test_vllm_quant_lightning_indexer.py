import pytest

from api.operator_api.op_latency_predict import op_latency_predict


ACCELERATOR = "core/config/arc_config/910B4/910B4.yaml"


def _dict_request(**input_overrides):
    input_dict = {
        "num_query_tokens": 8,
        "num_key_tokens": 4096,
        "num_query_heads": 64,
        "head_dim": 128,
        "sparse_count": 512,
        "batch_size": 2,
        "block_table_size": 64,
    }
    input_dict.update(input_overrides)
    return {
        "op_name": "VllmQuantLightningIndexer",
        "input_dict": input_dict,
        "backend_type": "theo",
        "core_num": 20,
        "accelerator": ACCELERATOR,
    }


def test_deepseek_dsa_main_path():
    result = op_latency_predict(_dict_request())

    assert "error" not in result
    assert result["latency"] > 0
    assert result["component_latency"]["CUBE"] > 0
    assert result["component_latency"]["VEC"] > 0
    # return_value=False: only [T, 1, sparse_count] INT32 is written.
    assert result["mem_volume"]["UB_2_L2"] == 8 * 512 * 4


def test_existing_lightning_indexer_alias_also_resolves():
    request = _dict_request()
    request["op_name"] = "LightningIndexer"
    result = op_latency_predict(request)
    assert "error" not in result


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_query_heads": 32}, "NQ=64"),
        ({"head_dim": 64}, "D=128"),
        ({"sparse_count": 8192}, "must not exceed"),
        ({"batch_size": 0}, "positive"),
    ],
)
def test_invalid_input_dict(overrides, message):
    result = op_latency_predict(_dict_request(**overrides))
    assert message in result["error"]
