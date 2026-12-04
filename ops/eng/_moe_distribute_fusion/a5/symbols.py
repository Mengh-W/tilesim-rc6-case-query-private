"""Shared symbolic dimensions for source-derived A5 MoE Dispatch/Combine DSLs."""
from core.frontend.dsl import T

(
    P, B, H, K, E, AIV_COUNT, BK, DX_BYTES, DP_BYTES, PAYLOAD_BYTES,
    W_RECORD_BYTES, PACKET_ELEMENTS, MAX_SEND_PER_AIV,
    MAX_RECV_PER_RANK, E_PER_RANK, COMM_BLOCKS,
    COMM_PAYLOAD_BYTES, COMM_PACKET_BYTES, COMM_FLAG_BYTES,
    QUANT_MODE, DTYPE_X, DTYPE_PAYLOAD,
    BUFFER_NUM, USE_CUMSUM, EXPERT_TOKEN_NUMS_TYPE, MAX_STATUS_PER_AIV,
    ACTIVE_AIV_COUNT,
) = T.define_symbol(27)

DTYPE_FP32 = "float32"
DTYPE_INT32 = "int32"
DTYPE_INT64 = "int64"
DTYPE_UINT8 = "uint8"

MAX_RECV_PER_EXPERT, MAX_RECV_PER_AIV, MAX_EXPERTS_PER_AIV, WINDOW_SLOT_STRIDE_BYTES, WINDOW_SLOT_STRIDE_ELEMENTS, PAYLOAD_ALIGN_BYTES, ASSIST_OFFSET_BYTES, BATCH_SRC_INFO_CNT = T.define_symbol(8)

# Source-derived capacity dimensions.  ``BK`` is the per-rank input route
# count; ``EXPAND_ROWS`` is the global dispatch output capacity consumed by
# Combine (global batch * min(local experts, top-k)).
(
    GLOBAL_BS,
    EXPAND_ROWS,
    RECV_AIV_NUM,
    SEND_AIV_NUM,
    EARLY_TOKEN_NUM,
    DISPATCH_BUFFER_NUM,
    CCL_BUFFER_SIZE,
    EP_RANK_ID,
    SHARED_EXPERT_NUM,
    SHARED_EXPERT_RANK_NUM,
    COMM_QUANT_MODE,
    DYNAMIC_SCALES_ROWS,
) = T.define_symbol(12)
