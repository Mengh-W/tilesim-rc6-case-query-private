import subprocess
import sys
from pathlib import Path

import pytest


pytest.importorskip("torch")


def test_npu_shim_preserves_native_global_torch_semantics():
    repo_root = Path(__file__).resolve().parents[6]
    code = r'''
import importlib.util
import torch

original_find_spec = importlib.util.find_spec
importlib.util.find_spec = (
    lambda name, *args, **kwargs:
    None if name == "torch_npu" else original_find_spec(name, *args, **kwargs)
)

from core.frontend.adaptor.pytorch.golden_npu_shim import apply_npu_patch

masked_fill = torch.Tensor.masked_fill
masked_fill_ = torch.Tensor.masked_fill_
autocast = torch.autocast
lstm_forward = torch.nn.LSTM.forward
apply_npu_patch(torch)

assert torch.Tensor.masked_fill is masked_fill
assert torch.Tensor.masked_fill_ is masked_fill_
assert torch.autocast is autocast
assert torch.nn.LSTM.forward is lstm_forward

mask = torch.ones((1, 4), dtype=torch.bool)
for dtype in (torch.float16, torch.bfloat16):
    out = torch.zeros((1, 4), dtype=dtype).masked_fill(mask, float("-inf"))
    assert torch.isneginf(out).all()
    assert torch.isnan(torch.softmax(out.float(), dim=-1)).all()

inplace = torch.zeros((1, 4), dtype=torch.float16)
inplace.masked_fill_(mask, float("-inf"))
assert torch.isneginf(inplace).all()
'''
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_npu_grouped_matmul_shim_respects_output_dtype():
    repo_root = Path(__file__).resolve().parents[6]
    code = r'''
import importlib.util
import torch

original_find_spec = importlib.util.find_spec
importlib.util.find_spec = (
    lambda name, *args, **kwargs:
    None if name == "torch_npu" else original_find_spec(name, *args, **kwargs)
)

from core.frontend.adaptor.pytorch.golden_npu_shim import apply_npu_patch
apply_npu_patch(torch)
import torch_npu

x = torch.empty((2, 4), dtype=torch.int8, device="meta")
weight = [torch.empty((4, 8), dtype=torch.int8, device="meta")]
out = torch_npu.npu_grouped_matmul(
    [x], weight, split_item=2, output_dtype=torch.float16,
)
assert len(out) == 1
assert out[0].shape == (2, 8)
assert out[0].dtype == torch.float16

q, q_scale = torch_npu.npu_dynamic_quant(out[0], dst_type=torch.int8)
assert q.shape == (2, 8)
assert q.dtype == torch.int8
assert q_scale.shape == (2,)
assert q_scale.dtype == torch.float32
'''
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
