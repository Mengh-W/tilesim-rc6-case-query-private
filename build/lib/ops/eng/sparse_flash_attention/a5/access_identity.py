# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Resolve supplied sparse indices/page tables into flattened KV row identities."""


def active_query_rows(shape):
    """Map compact tasks to allocated query rows; BSND retains batch padding."""
    if shape["layout_q"] == "TND":
        return tuple(range(shape["q_total"]))
    capacity = shape["q_total"] // shape["b"]
    return tuple(batch * capacity + row
                 for batch, length in enumerate(shape["q_batch_lengths"])
                 for row in range(length))


def sparse_physical_rows(shape, inputs):
    indices = inputs.get("sparse_indices_values")
    if indices is None:
        return None
    if len(indices) != shape["q_total"]:
        raise ValueError("sparse_indices_values needs one row per flattened query")
    q_lengths = shape["q_batch_lengths"]
    kv_lengths = shape["kv_batch_lengths"]
    table = inputs.get("block_table_values")
    if shape["page_attention"] and table is None:
        return None
    if table is not None and len(table) != shape["b"]:
        raise ValueError("block_table_values needs one row per batch")
    result = []
    for q in active_query_rows(shape):
        row = indices[q]
        if len(row) < shape["selected_k"]:
            raise ValueError("sparse index row is shorter than selected_k")
        if shape["layout_q"] == "BSND":
            batch = q // (shape["q_total"] // shape["b"])
        else:
            batch, end = 0, q_lengths[0]
            while q >= end and batch + 1 < len(q_lengths):
                batch += 1
                end += q_lengths[batch]
        physical = []
        for token in row[: shape["selected_k"]]:
            if type(token) is not int or not 0 <= token < kv_lengths[batch]:
                raise ValueError(
                    f"batch {batch}: token {token!r} is outside actual KV length {kv_lengths[batch]}"
                )
            if shape["page_attention"]:
                page, offset = divmod(token, shape["block_size"])
                if page >= len(table[batch]):
                    raise ValueError("sparse index exceeds supplied page table")
                block = table[batch][page]
                if type(block) is not int or not 0 <= block < shape["block_num"]:
                    raise ValueError("page-table block is outside the KV allocation")
                token = block * shape["block_size"] + offset
            elif shape["layout_kv"] == "BSND":
                token += batch * shape["kv_tokens"] // shape["b"]
            else:
                token += sum(kv_lengths[:batch])
            physical.append(token)
        result.append(tuple(physical))
    return tuple(result)
