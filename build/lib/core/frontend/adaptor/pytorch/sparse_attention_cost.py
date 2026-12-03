"""Small, value-free helpers for sparse-attention workload hints."""

from __future__ import annotations


UNLIMITED_TOKENS = 2147483647


def normalize_attention_tensors(q, k, v, layout, query_heads, kv_heads=0):
    """Return ``(B, Sq, Sk, Hq, Dq, Dv)`` from concrete input tensors."""
    layout = str(layout).upper()
    hq = int(query_heads)
    hk = int(kv_heads)
    if hq <= 0:
        return None
    try:
        if layout == "BSH":
            batch, sq, q_hidden = map(int, q.shape)
            sk, k_hidden, v_hidden = int(k.shape[1]), int(k.shape[2]), int(v.shape[2])
            dq = q_hidden // hq
            hk = hk or (k_hidden // dq)
            dv = v_hidden // hk
        elif layout == "SBH":
            sq, batch, q_hidden = map(int, q.shape)
            sk, k_hidden, v_hidden = int(k.shape[0]), int(k.shape[2]), int(v.shape[2])
            dq = q_hidden // hq
            hk = hk or (k_hidden // dq)
            dv = v_hidden // hk
        elif layout == "BSND":
            batch, sq, shape_heads, dq = map(int, q.shape)
            sk, hk, dv = int(k.shape[1]), int(k.shape[2]), int(v.shape[-1])
            if shape_heads != hq:
                return None
        elif layout == "BNSD":
            batch, shape_heads, sq, dq = map(int, q.shape)
            hk, sk, dv = int(k.shape[1]), int(k.shape[2]), int(v.shape[-1])
            if shape_heads != hq:
                return None
        else:
            return None
    except (IndexError, TypeError, ValueError, ZeroDivisionError):
        return None
    if min(batch, sq, sk, hq, hk, dq, dv) < 0 or hk <= 0 or hq % hk:
        return None
    return batch, sq, sk, hq, dq, dv


def count_structured_pairs(sq, sk, sparse_mode, pre_tokens=UNLIMITED_TOKENS,
                           next_tokens=UNLIMITED_TOKENS):
    """Count valid Q/K pairs for one batch and one head."""
    sq, sk, mode = max(0, int(sq)), max(0, int(sk)), int(sparse_mode)
    if mode == 2:  # left-up causal
        return sum(min(sk, row + 1) for row in range(sq))
    if mode == 3:  # right-down causal
        shift = sk - sq
        return sum(max(0, min(sk, row + shift + 1)) for row in range(sq))
    if mode == 4 and not (
        int(pre_tokens) == UNLIMITED_TOKENS
        and int(next_tokens) == UNLIMITED_TOKENS
    ):
        pre, nxt, shift = int(pre_tokens), int(next_tokens), sk - sq
        if pre < 0 or nxt < 0:
            raise ValueError("band pre_tokens/next_tokens must be non-negative")
        total = 0
        for row in range(sq):
            center = row + shift
            left = max(0, center - pre)
            right = min(sk - 1, center + nxt)
            total += max(0, right - left + 1)
        return total
    return sq * sk


def make_attention_cost(geometry, *, pairs_per_batch=None,
                        total_head_pairs=None, active_head_rows=None):
    """Create the aggregate rectangular proxy used by TileSim cost models."""
    batch, sq, _sk, heads, qk_dim, value_dim = geometry
    rows = batch * heads * sq
    if total_head_pairs is None:
        if pairs_per_batch is None:
            raise ValueError("pairs_per_batch or total_head_pairs is required")
        total_head_pairs = batch * heads * int(pairs_per_batch)
    total_head_pairs = max(0, int(total_head_pairs))
    active_rows = rows if active_head_rows is None else max(0, int(active_head_rows))
    width = max(1, (total_head_pairs + max(active_rows, 1) - 1) // max(active_rows, 1))
    return {
        "rows": rows,
        "width": width,
        "qk_dim": qk_dim,
        "value_dim": value_dim,
        "qk_macs": total_head_pairs * qk_dim,
        "pv_macs": total_head_pairs * value_dim,
    }


def _causal_rect_pairs(row_begin, row_end, col_begin, col_end, shift):
    """Count ``col <= row + shift`` inside one token rectangle."""
    total = 0
    for row in range(max(0, row_begin), max(0, row_end)):
        right = min(col_end - 1, row + shift)
        total += max(0, right - col_begin + 1)
    return total


def _block_pairs(row, col, sq, sk, block_size, causal):
    row_begin, col_begin = row * block_size, col * block_size
    row_end = min(sq, row_begin + block_size)
    col_end = min(sk, col_begin + block_size)
    if row_begin >= row_end or col_begin >= col_end:
        return 0
    if not causal:
        return (row_end - row_begin) * (col_end - col_begin)
    return _causal_rect_pairs(
        row_begin, row_end, col_begin, col_end, sk - sq,
    )


def _streaming_pairs(sq, sk, sink, local, causal, exact, block_size):
    if exact:
        total, shift = 0, sk - sq
        for row in range(sq):
            right = min(sk - 1, row + shift) if causal else sk - 1
            if right < 0:
                continue
            left = max(0, row + shift - (local - 1))
            sink_right = min(right, sink - 1)
            local_left = min(max(left, 0), right + 1)
            total += max(0, sink_right + 1)
            total += max(0, right - local_left + 1)
            total -= max(0, sink_right - local_left + 1)
        return total

    nrow = (sq + block_size - 1) // block_size
    ncol = (sk + block_size - 1) // block_size
    start = max((sq - sk) // block_size, 0) if causal else 0
    base_mr = (max(sk - sq, 0) + block_size - 1) // block_size + 1
    total = 0
    for row in range(nrow):
        if causal and row < start:
            continue
        mr = base_mr + (row - start) if causal else ncol
        win_begin, win_end = max(mr - local, 0), min(mr, ncol)
        for col in range(ncol):
            if col < sink or win_begin <= col < win_end:
                total += _block_pairs(
                    row, col, sq, sk, block_size, causal,
                )
    return total


def count_mixed_head_pairs(q_lengths, kv_lengths, head_mask_type,
                           streaming_info, base_blockmask, *, causal,
                           exact_streaming, block_size=128):
    """Count valid token pairs for mixed dense/block-sparse/streaming heads.

    ``base_blockmask`` is a nested Python list with shape
    ``[batch, block_sparse_heads, nrow, ncol]`` and True means keep.
    """
    q_lengths = [max(0, int(value)) for value in q_lengths]
    kv_lengths = [max(0, int(value)) for value in kv_lengths]
    head_types = [int(value) for value in head_mask_type]
    stream = [int(value) for value in streaming_info]
    if len(q_lengths) != len(kv_lengths) or len(stream) != 2 * len(head_types):
        raise ValueError("inconsistent BlockSparse attention metadata")
    block_rank = {}
    for head, kind in enumerate(head_types):
        if kind == 1:
            block_rank[head] = len(block_rank)
        elif kind not in {0, -1}:
            raise ValueError(f"unsupported head_mask_type {kind}")

    total = 0
    for batch, (sq, sk) in enumerate(zip(q_lengths, kv_lengths)):
        dense_pairs = (
            _causal_rect_pairs(0, sq, 0, sk, sk - sq)
            if causal else sq * sk
        )
        for head, kind in enumerate(head_types):
            if kind == 0:
                total += dense_pairs
            elif kind == -1:
                total += _streaming_pairs(
                    sq, sk, stream[2 * head], stream[2 * head + 1],
                    bool(causal), bool(exact_streaming), int(block_size),
                )
            else:
                mask = base_blockmask[batch][block_rank[head]]
                for row, columns in enumerate(mask):
                    for col, keep in enumerate(columns):
                        if keep:
                            total += _block_pairs(
                                row, col, sq, sk, int(block_size), bool(causal),
                            )
    return total
