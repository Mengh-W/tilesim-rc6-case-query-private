"""Single-layer LSTM theoretical expansion.

The L4 golden exports ``aten.lstm.input`` directly. This expansion keeps the
input dtype, aggregates uniform time-step work into two full-workload gate
GEMMs, and models gate activations and recurrent state updates without
unrolling the sequence.
"""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_shape, output_dtype, input_dtype


def _prod(values):
    return math.prod(int(v) for v in values) if values else 1


def _view(name, source, shape, dtype, **attrs):
    return (
        TileOpCode.VIEW,
        name,
        [source],
        {**attrs, "_output_shape": list(shape), "_output_dtype": dtype},
        MemLoc.GM,
    )


def _sigmoid_ops(prefix, source, shape, dtype):
    neg = f"{prefix}_neg"
    exp = f"{prefix}_exp"
    denom = f"{prefix}_denom"
    one = f"{prefix}_one"
    out = f"{prefix}_out"
    attrs = {"_output_shape": list(shape), "_output_dtype": dtype}
    return out, [
        (TileOpCode.MULS, neg, [source], {**attrs, "scalar": -1.0}, MemLoc.GM),
        (TileOpCode.EXP, exp, [neg], attrs, MemLoc.GM),
        (TileOpCode.ADDS, denom, [exp], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.VEC_DUP, one, [], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.DIV, out, [one, denom], attrs, MemLoc.GM),
    ]


def _tanh_ops(prefix, source, shape, dtype):
    neg2 = f"{prefix}_neg2"
    exp = f"{prefix}_exp"
    denom = f"{prefix}_denom"
    two = f"{prefix}_two"
    frac = f"{prefix}_frac"
    out = f"{prefix}_out"
    attrs = {"_output_shape": list(shape), "_output_dtype": dtype}
    return out, [
        (TileOpCode.MULS, neg2, [source], {**attrs, "scalar": -2.0}, MemLoc.GM),
        (TileOpCode.EXP, exp, [neg2], attrs, MemLoc.GM),
        (TileOpCode.ADDS, denom, [exp], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.VEC_DUP, two, [], {**attrs, "scalar": 2.0}, MemLoc.GM),
        (TileOpCode.DIV, frac, [two, denom], attrs, MemLoc.GM),
        (TileOpCode.ADDS, out, [frac], {**attrs, "scalar": -1.0}, MemLoc.GM),
    ]


def _resolve_operands(node, inputs):
    """Normalize export ``lstm.input`` and legacy/mkldnn operand order.

    Export flattens the two tensor lists as::

        x, h_0, c_0, weight_ih, weight_hh, [bias_ih, bias_hh]

    Legacy/mkldnn traces historically use::

        x, weight_ih, weight_hh, [bias_ih, bias_hh], h_0, c_0, ...
    """
    shapes = list(getattr(node, "input_shapes", []) or [])
    if len(inputs) < 5 or len(shapes) < 5:
        raise ValueError("lstm requires x, h/c states, and input/recurrent weights")

    export_order = (
        len(shapes[1]) == 3
        and len(shapes[2]) == 3
        and len(shapes[3]) == 2
        and len(shapes[4]) == 2
    )
    if export_order:
        x, h_0, c_0, weight_ih, weight_hh = inputs[:5]
        bias_ih = inputs[5] if len(inputs) > 5 and len(shapes[5]) == 1 else None
        bias_hh = inputs[6] if len(inputs) > 6 and len(shapes[6]) == 1 else None
        indices = {"x": 0, "h": 1, "c": 2, "w_ih": 3, "w_hh": 4}
    else:
        x, weight_ih, weight_hh = inputs[:3]
        bias_ih = inputs[3] if len(inputs) > 3 and len(shapes[3]) == 1 else None
        bias_hh = inputs[4] if len(inputs) > 4 and len(shapes[4]) == 1 else None
        state_start = 5 if bias_ih is not None and bias_hh is not None else 3
        if len(inputs) <= state_start + 1:
            raise ValueError("legacy lstm trace is missing h_0/c_0")
        h_0, c_0 = inputs[state_start:state_start + 2]
        indices = {"x": 0, "w_ih": 1, "w_hh": 2, "h": state_start, "c": state_start + 1}

    return {
        "x": x,
        "h": h_0,
        "c": c_0,
        "w_ih": weight_ih,
        "w_hh": weight_hh,
        "bias_ih": bias_ih,
        "bias_hh": bias_hh,
        "indices": indices,
    }


@register_expansion("lstm")
def expand_lstm(node, inputs, output, dtype_expr, shape_expr):
    operands = _resolve_operands(node, inputs)
    idx = operands["indices"]
    x_shape = input_shape(node, idx["x"])
    h_shape = input_shape(node, idx["h"])
    c_shape = input_shape(node, idx["c"])
    w_ih_shape = input_shape(node, idx["w_ih"])
    w_hh_shape = input_shape(node, idx["w_hh"])
    out_shape = output_shape(node, 0, fallback=shape_expr)
    out_dtype = output_dtype(node, 0, fallback=dtype_expr)
    compute_dtype = input_dtype(node, idx["x"], fallback=out_dtype) or DType.FP16

    if not all((x_shape, h_shape, c_shape, w_ih_shape, w_hh_shape, out_shape)):
        raise ValueError("lstm requires known input, state, weight, and output shapes")
    if len(x_shape) != 3 or len(h_shape) != 3 or len(c_shape) != 3:
        raise ValueError(f"lstm expects rank-3 x/h/c, got {x_shape}, {h_shape}, {c_shape}")

    hidden = int(h_shape[-1])
    input_size = int(x_shape[-1])
    tokens = _prod(x_shape[:-1])
    if tuple(w_ih_shape) != (4 * hidden, input_size):
        raise ValueError(
            f"lstm weight_ih must be {(4 * hidden, input_size)}, got {tuple(w_ih_shape)}"
        )
    if tuple(w_hh_shape) != (4 * hidden, hidden):
        raise ValueError(
            f"lstm weight_hh must be {(4 * hidden, hidden)}, got {tuple(w_hh_shape)}"
        )

    gates_shape = [tokens, 4 * hidden]
    state_shape = [tokens, hidden]
    recurrent_h = f"{output}_lstm_recurrent_h"
    recurrent_c = f"{output}_lstm_recurrent_c"
    x_gates = f"{output}_lstm_x_gates"
    h_gates = f"{output}_lstm_h_gates"
    gates = f"{output}_lstm_gates"
    ops = [
        _view(recurrent_h, operands["h"], state_shape, compute_dtype,
              semantic="all recurrent hidden states proxy"),
        _view(recurrent_c, operands["c"], state_shape, compute_dtype,
              semantic="all recurrent cell states proxy"),
        (TileOpCode.GEMM, x_gates, [operands["x"], operands["w_ih"]],
         {"_output_shape": gates_shape, "_output_dtype": compute_dtype}, MemLoc.L0C),
        (TileOpCode.GEMM, h_gates, [recurrent_h, operands["w_hh"]],
         {"_output_shape": gates_shape, "_output_dtype": compute_dtype}, MemLoc.L0C),
        (TileOpCode.ADD, gates, [x_gates, h_gates],
         {"_output_shape": gates_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ]

    if operands["bias_ih"] is not None:
        biased = f"{output}_lstm_bias_ih"
        ops.append((TileOpCode.ADD, biased, [gates, operands["bias_ih"]],
                    {"_output_shape": gates_shape, "_output_dtype": compute_dtype}, MemLoc.GM))
        gates = biased
    if operands["bias_hh"] is not None:
        biased = f"{output}_lstm_bias_hh"
        ops.append((TileOpCode.ADD, biased, [gates, operands["bias_hh"]],
                    {"_output_shape": gates_shape, "_output_dtype": compute_dtype}, MemLoc.GM))
        gates = biased

    sigmoid_raw = f"{output}_lstm_sigmoid_raw"
    candidate_raw = f"{output}_lstm_candidate_raw"
    ops.extend([
        _view(sigmoid_raw, gates, [tokens, 3 * hidden], compute_dtype,
              semantic="input/forget/output gate slices"),
        _view(candidate_raw, gates, state_shape, compute_dtype,
              semantic="candidate gate slice"),
    ])
    sigmoid, sigmoid_ops = _sigmoid_ops(
        f"{output}_lstm_sigmoid", sigmoid_raw, [tokens, 3 * hidden], compute_dtype
    )
    candidate, candidate_ops = _tanh_ops(
        f"{output}_lstm_candidate", candidate_raw, state_shape, compute_dtype
    )
    ops.extend(sigmoid_ops)
    ops.extend(candidate_ops)

    input_gate = f"{output}_lstm_input_gate"
    forget_gate = f"{output}_lstm_forget_gate"
    output_gate = f"{output}_lstm_output_gate"
    ops.extend([
        _view(input_gate, sigmoid, state_shape, compute_dtype, semantic="input gate"),
        _view(forget_gate, sigmoid, state_shape, compute_dtype, semantic="forget gate"),
        _view(output_gate, sigmoid, state_shape, compute_dtype, semantic="output gate"),
    ])

    forget_c = f"{output}_lstm_forget_c"
    input_g = f"{output}_lstm_input_g"
    cell = f"{output}_lstm_cell"
    attrs = {"_output_shape": state_shape, "_output_dtype": compute_dtype}
    ops.extend([
        (TileOpCode.MUL, forget_c, [forget_gate, recurrent_c], attrs, MemLoc.GM),
        (TileOpCode.MUL, input_g, [input_gate, candidate], attrs, MemLoc.GM),
        (TileOpCode.ADD, cell, [forget_c, input_g], attrs, MemLoc.GM),
    ])
    tanh_cell, tanh_cell_ops = _tanh_ops(
        f"{output}_lstm_tanh_cell", cell, state_shape, compute_dtype
    )
    ops.extend(tanh_cell_ops)
    hidden_flat = f"{output}_lstm_hidden"
    ops.append((TileOpCode.MUL, hidden_flat, [output_gate, tanh_cell], attrs, MemLoc.GM))
    ops.append(_view(output, hidden_flat, out_shape, out_dtype, semantic="LSTM output sequence"))

    node_outputs = list(getattr(node, "outputs", []) or [])
    if len(node_outputs) > 1:
        h_n_dtype = output_dtype(node, 1, fallback=out_dtype)
        ops.append(_view(node_outputs[1], hidden_flat, h_shape, h_n_dtype,
                         semantic="final recurrent hidden state"))
    if len(node_outputs) > 2:
        c_n_dtype = output_dtype(node, 2, fallback=out_dtype)
        ops.append(_view(node_outputs[2], cell, c_shape, c_n_dtype,
                         semantic="final recurrent cell state"))
    return ops
