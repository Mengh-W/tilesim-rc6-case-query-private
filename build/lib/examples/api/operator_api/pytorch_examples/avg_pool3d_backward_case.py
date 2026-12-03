import torch


def model(grad_output, self_tensor):
    return torch.ops.aten.avg_pool3d_backward.default(
        grad_output,
        self_tensor,
        [1, 7, 1],
        [2, 1, 4],
        [0, 0, 0],
        False,
        True,
        None,
    )


def get_inputs():
    return [
        torch.empty((9, 1, 10, 2, 65), dtype=torch.float32, device="meta"),
        torch.empty((9, 1, 19, 8, 257), dtype=torch.float32, device="meta"),
    ]
