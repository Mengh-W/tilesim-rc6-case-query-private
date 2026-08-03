"""大 case 验证: 构造计算受限的卷积 (NPU 计算 >> ~45us launch 开销), 测模型 vs 实测."""
import sys, time
sys.path.insert(0, "/home/w00923580/tilesim_run")
import torch
import torch_npu  # noqa
import torch.nn as nn
from core.frontend.adaptor.pytorch import pt_to_roofline

ACCEL = "core/config/arc_config/910B1/910B1_1800.yaml"

# 大卷积配置 (N,C,H,W, out, k, stride, groups) — 计算量足够大
CASES = [
    ("Conv2d 16x128x56x56->256 k3",  nn.Conv2d(128,256,3,1,1), (16,128,56,56)),
    ("Conv2d 8x256x56x56->512 k3",   nn.Conv2d(256,512,3,1,1), (8,256,56,56)),
    ("Conv2d 4x512x28x28->1024 k3",  nn.Conv2d(512,1024,3,1,1), (4,512,28,28)),
    ("Conv2d 32x64x56x56->128 k3",   nn.Conv2d(64,128,3,1,1), (32,64,56,56)),
    ("Depthwise 16x256x56x56 k3",    nn.Conv2d(256,256,3,1,1,groups=256), (16,256,56,56)),
]


def npu_time(model, x):
    model = model.npu(); x = x.npu()
    with torch.no_grad():
        for _ in range(5): model(x)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(30): model(x)
        torch.npu.synchronize()
        return (time.perf_counter() - t0) / 30 * 1e6


print(f"{'config':<34} {'model_us':>9} {'measured_us':>12} {'m/d':>6}")
for name, conv, shape in CASES:
    x = torch.randn(*shape, dtype=torch.float32)
    m = nn.Sequential(conv)  # 包装成 module, forward(x)
    try:
        res = pt_to_roofline(model_fn=m, sample_inputs=[x], op_name=name, accelerator=ACCEL, strict=False)
        mu = res.latency
    except Exception as e:
        mu = None; print(f"{name}: model FAIL {type(e).__name__}: {str(e)[:80]}")
    try:
        du = npu_time(m, x)
    except Exception as e:
        du = None; print(f"{name}: npu FAIL {type(e).__name__}: {str(e)[:80]}")
    r = f"{mu/du:.2f}" if (mu and du) else "n/a"
    print(f"{name:<34} {mu:>9.2f} {du:>12.2f} {r:>6}")
