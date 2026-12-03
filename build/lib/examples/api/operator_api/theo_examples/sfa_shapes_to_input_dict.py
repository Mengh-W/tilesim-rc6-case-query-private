# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Convert SparseFlashAttention shape-style input into the theo input_dict form.

Example:
    python examples/api/operator_api/theo_examples/sfa_shapes_to_input_dict.py \
        --input-shapes '[[4096,16,512],[1065,128,1,512],[1065,128,1,512],[4096,1,2048],[2,32],[2],[2],[4096,16,64],[1065,128,1,64]]' \
        --run
"""

import argparse
import json
import os
import sys
from typing import Any


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, REPO_ROOT)


def _load_json_arg(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def _validate_shape(name: str, shape: list[int], rank: int) -> None:
    if len(shape) != rank:
        raise ValueError(f"{name} shape must be rank {rank}, got {shape}")
    if any(int(dim) <= 0 for dim in shape):
        raise ValueError(f"{name} shape dimensions must be positive, got {shape}")


def convert_sfa_shapes_to_input_dict(
    input_shapes: list[list[int]],
    input_dtype: str,
    sparse_access_scope: str,
    s1: int | None = None,
) -> dict[str, Any]:
    if len(input_shapes) != 9:
        raise ValueError("SFA shape-style input must contain 9 input shapes")

    q_shape = [int(dim) for dim in input_shapes[0]]
    k_shape = [int(dim) for dim in input_shapes[1]]
    v_shape = [int(dim) for dim in input_shapes[2]]
    sparse_indices_shape = [int(dim) for dim in input_shapes[3]]
    block_table_shape = [int(dim) for dim in input_shapes[4]]
    actual_q_shape = [int(dim) for dim in input_shapes[5]]
    actual_kv_shape = [int(dim) for dim in input_shapes[6]]
    q_rope_shape = [int(dim) for dim in input_shapes[7]]
    k_rope_shape = [int(dim) for dim in input_shapes[8]]

    _validate_shape("query", q_shape, 3)
    _validate_shape("key", k_shape, 4)
    _validate_shape("value", v_shape, 4)
    _validate_shape("sparse_indices", sparse_indices_shape, 3)
    _validate_shape("block_table", block_table_shape, 2)
    _validate_shape("actual_seq_lengths_query", actual_q_shape, 1)
    _validate_shape("actual_seq_lengths_kv", actual_kv_shape, 1)
    _validate_shape("query_rope", q_rope_shape, 3)
    _validate_shape("key_rope", k_rope_shape, 4)

    qt, qn, q_dim = q_shape
    block_num, block_size, kvn, k_dim = k_shape
    _, _, v_kvn, v_dim = v_shape
    sparse_qt, sparse_kvn, topk = sparse_indices_shape
    b, _ = block_table_shape
    q_rope_qt, q_rope_qn, tail_dim = q_rope_shape
    _, _, k_rope_kvn, k_rope_dim = k_rope_shape

    if k_shape[:3] != v_shape[:3]:
        raise ValueError(f"key/value PA_BSND prefix mismatch: {k_shape[:3]} vs {v_shape[:3]}")
    if sparse_qt != qt:
        raise ValueError(f"sparse_indices T must match query T: {sparse_qt} vs {qt}")
    if sparse_kvn != kvn:
        raise ValueError(f"sparse_indices KV_N must match key KV_N: {sparse_kvn} vs {kvn}")
    if v_kvn != kvn:
        raise ValueError(f"value KV_N must match key KV_N: {v_kvn} vs {kvn}")
    if q_rope_qt != qt or q_rope_qn != qn:
        raise ValueError(f"query_rope prefix must match query [T,N]: {q_rope_shape[:2]} vs {q_shape[:2]}")
    if k_rope_kvn != kvn:
        raise ValueError(f"key_rope KV_N must match key KV_N: {k_rope_kvn} vs {kvn}")
    if k_rope_dim != tail_dim:
        raise ValueError(f"key_rope tail dim must match query_rope tail dim: {k_rope_dim} vs {tail_dim}")
    if actual_q_shape[0] != b or actual_kv_shape[0] != b:
        raise ValueError(
            f"actual_seq_lengths shape must match batch from block_table: "
            f"actual_q={actual_q_shape}, actual_kv={actual_kv_shape}, B={b}"
        )

    if s1 is None:
        if qt % b != 0:
            raise ValueError(f"query T={qt} is not divisible by B={b}; pass --s1 explicitly")
        s1 = qt // b

    if b * s1 != qt:
        raise ValueError(f"B*s1 must equal query T for this tensor-level model: {b}*{s1} != {qt}")

    return {
        "b": b,
        "s1": s1,
        "n1": qn,
        "n2": kvn,
        "d1": q_dim,
        "tail_dim": tail_dim,
        "d2": v_dim,
        "topk": topk,
        "input_dtype": input_dtype,
        "sparse_access_scope": sparse_access_scope,
        "pa_block_num": block_num,
        "pa_block_size": block_size,
        "pa_blocks_per_batch": block_table_shape[1],
        "layout_query": "TND",
        "layout_kv": "PA_BSND",
    }


def build_request(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "op_name": args.op_name,
        "backend_type": args.backend_type,
        "accelerator": args.accelerator,
        "core_num": args.core_num,
        "input_dict": convert_sfa_shapes_to_input_dict(
            args.input_shapes,
            args.input_dtype,
            args.sparse_access_scope,
            args.s1,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert SparseFlashAttention input_shapes to theo input_dict and optionally run the model."
    )
    parser.add_argument("--input-shapes", required=True, type=_load_json_arg)
    parser.add_argument("--input-dtype", default="FLOAT16")
    parser.add_argument("--sparse-access-scope", default="per_token")
    parser.add_argument("--s1", type=int, default=None, help="Per-batch query length. Defaults to query_T / B.")
    parser.add_argument("--op-name", default="SparseFlashAttention")
    parser.add_argument("--backend-type", default="theo")
    parser.add_argument("--accelerator", default="core/config/arc_config/910B4/910B4.yaml")
    parser.add_argument("--core-num", type=int, default=20)
    parser.add_argument("--run", action="store_true", help="Run op_latency_predict with the converted request.")
    args = parser.parse_args()

    request = build_request(args)
    if args.run:
        from api.operator_api.op_latency_predict import op_latency_predict

        print(json.dumps(op_latency_predict(request), indent=2, ensure_ascii=False))
        return

    print(json.dumps(request, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
