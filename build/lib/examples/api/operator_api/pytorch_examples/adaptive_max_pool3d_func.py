import torch
import torch.nn.functional as F


def model(x):
    return F.adaptive_max_pool3d(x, (1, 1, 1), return_indices=True)


def get_inputs():
    return [
        torch.empty((17, 782, 8, 7), dtype=torch.float16, device="meta"),
    ]
