"""Frozen RC6 legacy feature names consumed by the fitted model."""

COMMUNICATION_FEATURES = (
    "inter_payload_bytes",
    "intra_payload_bytes",
    "node_injection_bytes",
    "inter_peers",
    "intra_peers",
    "inter_route_count",
    "intra_route_count",
    "remote_nodes",
)

LEGACY_PHYSICAL_FEATURES = {
    "mte2": (
        "copy_ops", "local_input_bytes", "payload_bytes", "peer_count",
        "quant_work", "state_work", "window_inter_bytes",
        "window_intra_bytes", "window_local_bytes",
    ),
    "mte3": (
        "copy_ops", "group_phases", "inter_peers", "intra_peers",
        "local_output_bytes", "payload_bytes", "peer_count",
        "quant_scale_bytes", "self_peer", "send_inter_bytes",
        "send_intra_bytes", "send_local_bytes", "state_work",
    ),
    "scalar": (
        "group_phases", "index_work", "peer_count", "phase_scan_work",
        "receive_work", "remote_peer_control", "route_inter_work",
        "route_intra_work", "route_local_work", "route_work", "state_work",
    ),
    "vec": (
        "gather_work", "phase_scan_work", "quant_work", "reduce_work",
        "route_reduction_work", "row_work", "state_work",
    ),
}
