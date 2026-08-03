"""NPU 实测 vs 模型理论延迟对比 (验证 conv costmodel). 910B3 上跑 torch_npu conv 计时."""
import sys, json, importlib.util, statistics, time
sys.path.insert(0, "/home/w00923580/tilesim_run")
import torch
import torch_npu  # noqa
from core.frontend.adaptor.pytorch import pt_to_roofline

ACCEL = "core/config/arc_config/910B1/910B1_1800.yaml"
CONVS = [
    ("ConvStandard2d",  "level3/7_ConvStandard2d.py"),
    ("ConvDepthwise2d", "level3/9_ConvDepthwise2d.py"),
    ("ConvTranspose2d", "level3/10_ConvTranspose2d.py"),
    ("ConvStandard3d",  "level3/8_ConvStandard3d.py"),
]
N_CASES = 8          # 每个算子抽前 8 个 case
N_REPEAT = 20        # 每个 case 计时次数


def load(path, tag):
    spec = importlib.util.spec_from_file_location(f"v_{tag}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def npu_time(model, x):
    model = model.npu(); x = x.npu()
    with torch.no_grad():
        for _ in range(5):  # warmup
            model(x)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_REPEAT):
            model(x)
        torch.npu.synchronize()
        t1 = time.perf_counter()
    return (t1 - t0) / N_REPEAT * 1e6  # us


print(f"{'op':<16} {'case':<4} {'shape':<22} {'model_us':>9} {'measured_us':>12} {'m/d':>6}")
rows = []
for name, rel in CONVS:
    path = f"/home/w00923580/tilesim_run/npu_benchmark/{rel}"
    mod = load(path, name)
    groups = mod.get_input_groups()
    for i, g in enumerate(groups[:N_CASES]):
        x, cfg = g[0], g[1:]
        model = mod.Model(*cfg)
        try:
            res = pt_to_roofline(model_fn=model, sample_inputs=[x], op_name=name,
                                 accelerator=ACCEL, strict=False)
            m_us = res.latency
        except Exception:
            m_us = None
        try:
            d_us = npu_time(model, x)
        except Exception as e:
            d_us = None
        ratio = f"{m_us/d_us:.2f}" if (m_us and d_us) else "n/a"
        sh = "x".join(str(s) for s in x.shape)
        print(f"{name:<16} {i:<4} {sh:<22} {m_us:>9.3f} {d_us:>12.3f} {ratio:>6}")
        rows.append({"op": name, "case": i, "shape": sh, "model": m_us, "measured": d_us})
json.dump(rows, open("/tmp/conv_validate.json", "w"), indent=2)
print("\nsaved /tmp/conv_validate.json")
