import sys, json, importlib.util, statistics
sys.path.insert(0, "/home/w00923580/tilesim_run")
import torch
from core.frontend.adaptor.pytorch import pt_to_roofline

ACCEL = "core/config/arc_config/910B1/910B1_1800.yaml"
CONVS = [
    ("ConvStandard1d",  "level3/6_ConvStandard1d.py"),
    ("ConvStandard2d",  "level3/7_ConvStandard2d.py"),
    ("ConvStandard3d",  "level3/8_ConvStandard3d.py"),
    ("ConvDepthwise2d", "level3/9_ConvDepthwise2d.py"),
    ("ConvTranspose2d", "level3/10_ConvTranspose2d.py"),
]

def load(path, tag):
    spec = importlib.util.spec_from_file_location(f"c_{tag}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

out = {}
for name, rel in CONVS:
    path = f"/home/w00923580/tilesim_run/npu_benchmark/{rel}"
    mod = load(path, name)
    groups = mod.get_input_groups()
    oks, lats, first_err = 0, [], ""
    for i, g in enumerate(groups):
        x, cfg = g[0], g[1:]            # [x, in_ch, out_ch, k, stride, pad, dil, groups, bias]
        model = mod.Model(*cfg)
        try:
            res = pt_to_roofline(model_fn=model, sample_inputs=[x], op_name=name,
                                 accelerator=ACCEL, strict=False)
            lats.append(res.latency); oks += 1
        except Exception as e:
            if not first_err: first_err = f"{type(e).__name__}: {str(e).splitlines()[0][:150]}"
    if oks:
        print(f"[{name}] OK {oks}/{len(groups)}  lat(us): min={min(lats):.4f} p50={statistics.median(lats):.4f} max={max(lats):.4f}")
    else:
        print(f"[{name}] FAIL 0/{len(groups)}  {first_err}")
    out[name] = {"ok": oks, "total": len(groups), "lats": lats, "err": first_err}
json.dump(out, open("/tmp/conv.json", "w"))
print("saved /tmp/conv.json")
