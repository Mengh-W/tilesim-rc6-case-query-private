# 接入 PyTorch 前端

PyTorch adaptor 接收 Python callable 和一组样例张量，默认通过 `torch.export` 获得 ATen FX Graph，映射成 TS-MIR 后交给理论后端。按模型的输入顺序提供样例，保留实际 shape 与 dtype。依赖张量数值的 Python 分支和循环可能无法导出。公式与计算图的对应关系、结果字段和偏差排查见[理论结果解读](theo_limit_pytorch_guide.md)。

## Python 接口

从仓库根目录在已安装 PyTorch 和项目依赖的环境中运行。下面用两个矩形矩阵检验左右输入次序。meta 张量适用于这个只由形状和类型决定计算图的例子。

```python
import torch

from core.arch import ArchName, BuiltinHardwareTarget
from core.frontend.adaptor.pytorch.pipeline import TheoFrontendConfig, pt_to_roofline


def matmul(a, b):
    return a @ b


inputs = [
    torch.empty((32, 48), dtype=torch.float16, device="meta"),
    torch.empty((48, 64), dtype=torch.float16, device="meta"),
]
result = pt_to_roofline(
    model_fn=matmul,
    sample_inputs=inputs,
    op_name="matmul_32_48_64",
    target=BuiltinHardwareTarget(ArchName.N910B1),
    theo_frontend_config=TheoFrontendConfig(strict=True, fallback_to_legacy_fx=False),
)
print(result.frontend_report["frontend"], result.latency)
```

`target` 选择硬件，也可给 `backend_config` 传入完整后端配置。`frontend`、`strict`、分解、图导出及白盒审阅选项都属于 `TheoFrontendConfig`。需要对同一张图比较多个目标时，先调用 `pt_to_mir()`，再将返回值传给 `evaluate_mir_roofline()`。

| 配置字段 | 用途 |
| --- | --- |
| `frontend`、`fallback_to_legacy_fx` | 默认 `"export"`。导出失败时默认尝试旧 FX 路径。要定位原始异常或确保两次都使用 export，设 `fallback_to_legacy_fx=False`。可显式选择 `"legacy_fx"`。 |
| `export_strict`、`strict` | 前者控制 PyTorch 导出，后者控制未映射算子的处理，两者默认均为 `True`。关闭映射严格检查可能跳过计算。 |
| `decomposition` | 默认 `"none"`，保留导出图粒度。`"aten"`、`"core_aten"` 使用 PyTorch 分解，`"custom"` 配合 `decomposition_table` 指定分解。 |
| `custom_op_references` | 将自定义 op 的 overload 映射到具有相同输入、输出语义的 PyTorch 实现。 |
| `loop_handling` | 默认 `"auto"`，对可识别的规则 Python 循环进行压缩。排查展开后的图时可设为 `"off"`。 |
| `dump_exported_graph` | 指定保存 export 图与节点报告的目录，便于定位输入类型、形状或意外的中间节点。 |
| `export_whitebox_review`、`whitebox_review_dir` | 生成逐算子 CSV 并选择目录，实际路径见 `result.whitebox_review_path`。 |

## 命令行

示例 CLI 会实例化脚本中的 `Model()`，然后调用同一模块中的 `get_inputs()`。普通函数可以直接走上面的 Python 接口。[示例脚本](../../examples/api/operator_api/pytorch_examples/attention_model.py)

```bash
python -m examples.api.operator_api.pytorch_examples.main --script examples/api/operator_api/pytorch_examples/attention_model.py --arch 910B1 --export-whitebox-review --whitebox-review-dir output/pytorch_review
```

`--arch` 选择内置架构，`--config-path` 选择自定义硬件 YAML，二者互斥。CLI 输出时延与 AIC/AIV 分项，启用白盒输出时还会打印 CSV 路径。

## 缺少映射时如何扩展

1. 在 export 节点报告中找到算子的实际 `target`、输出 shape 和 dtype。已有 ATen 别名先检查 `ATEN_ALIASES`。确认映射会消费转置、轴、广播等会改变计算量的参数。[映射表与分类](../../core/frontend/adaptor/pytorch/op_mapper.py)
2. 对外部 custom op，在配置的 `custom_op_references` 中提供等价实现。也可用 `register_custom_op_reference` 注册可复用实现。export 对该 overload 优先使用 reference，其次查找传入的 decomposition table。实际选用的策略记录在 `frontend_report["custom_op_lowering"]`。[自定义算子回归用例](../../tests/ut/core/frontend/adaptor/pytorch/test_export_custom_op_lowering.py)
3. 若需要长期支持，能用一条已有 TileOp 表达的操作加入 `DIRECT_MAP` 并处理所需属性。多条 TileOp 的组合在 `expansions/` 实现并注册到 `EXPANSIONS`。仅改变形状且按当前模型无需计费的操作才归入 metadata。按真实输入在严格模式下检查输出、映射、工作量及访存。[复合算子注册](../../core/frontend/adaptor/pytorch/expansions/__init__.py)
