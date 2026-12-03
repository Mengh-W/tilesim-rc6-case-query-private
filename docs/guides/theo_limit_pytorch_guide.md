# PyTorch 理论模型的计算图与结果解读

理论模型根据给定算法和输入，估算计算、数据搬运及其在目标架构上的时延。复现实验要记录输入 shape、dtype、硬件配置、前端和分解模式。可运行的 Python 示例、CLI 和映射扩展方法见[接入 PyTorch 前端](frontend_adaptor_guide.md)。

## 从公式得到计算图

1. **写出输入和输出。** 区分张量、权重与标量常数，标出每个维度的物理含义、归约轴、广播方式及输出 dtype。以末维长度为 D 的 RMSNorm 为例，`rstd = rsqrt(mean(x², dim=-1, keepdim=True) + ε)`，`y = (x * rstd) * gamma`。若 x 为 `[B,S,D]`，则 rstd 为 `[B,S,1]`。图中先按末维归约，再对每个统计值加标量 ε，最后将 `gamma[D]` 广播到输出。归约读取 `B*S*D` 个元素，随后只对 `B*S` 个统计值加 ε。把 mean 换成 sum 会改变算法。
2. **保持有效计算域。** 稀疏注意力若先选中 K/V 页，再执行 QK 乘法，就在图中表达选择后的 K/V 长度。将全部页乘完再掩码会扩大计算域。反过来，如果被测实现确实对完整长度做密集乘法，则应保留该开销。
3. **保持数据移动和类型转换。** 用实际实现采用的视图、广播或复制表达 GQA 等分组数据。显式复制 K/V 会产生与逻辑复用不同的中间张量。照原实现放置类型转换，分别核对乘法输入、累加、归一化和输出的精度。
4. **验证参考实现。** 先在小输入上对照数值、输出 shape 和 dtype，再用目标 shape 导出图。沿关键的 matmul、reduce、cast 和最终输出核对形状，共享的中间值、有效 token 数以及多输出也要对齐。数据依赖的计算域应选有代表性的输入分别评估，并记录其覆盖范围。

## 读出时延

| 结果字段 | 对应问题 |
| --- | --- |
| `kernel_body_latency` | 目标架构按已建模的计算、搬运及重叠关系给出的 kernel 本体估计，单位 µs。 |
| `kernel_launch_overhead`、`latency` | 前者是架构配置给出的启动开销，返回的总时延为本体加启动开销。与设备数据对照时先统一计时边界。 |
| `aic_time`、`aiv_time` | 分别观察 Cube 核和 Vector 核的时间；二者可能重叠。 |
| `aic_cube_time`、`aiv_vec_time` 及各 MTE 分项 | 在同一架构与输入下对比计算和搬运的相对成本。各 pipe 分项可能并行，直接相加会重复计时。 |

如果 AIV 时间占主导，先核对映射出的向量工作量和各条搬运路径。若计算规模、分项耗时均合理而设备总时延仍偏高，再比较实际实现的 tiling、同步、缓存和 launch 边界。设备实测或 ENG 事件 trace 能提供这些实现细节。

## 审阅导出与成本

- 先看 `result.frontend_report["frontend"]`。若发生自动回退，`fallback_from` 和 `fallback_reason` 会记录原路径和原因。成功的 export 报告含 `decomposition`、`nodes`、`final_output_names`，可按节点的 `target`、`shapes`、`dtypes` 核对公式。自定义算子的分解策略在 `custom_op_lowering` 中。
- 严格模式遇到缺少映射的操作会报错。宽松模式可能放行未计费的节点，保留其输出供下游使用，这会漏算工作量。严格模式通过也可能用了近似成本，按实际算子检查映射中的 `approx_reason`。[映射实现](../../core/frontend/adaptor/pytorch/op_mapper.py)
- 启用白盒 CSV 后，按 `torch_op_id` 查看同一节点的 `torch`、`mapping`、`tileop`、`memory` 和 `sum` 行。以 `tileop_code` 和 `workload` 查计算量，以 `memory_path`、`memory_bytes` 与 `memory_time_us` 查搬运。例如，若矩形乘法的 K 或输出 dtype 不符，应先修正输入或映射，再比较时延。[CSV 字段与生成逻辑](../../core/frontend/adaptor/pytorch/whitebox_review.py)
