# Triton TileOp 实测成本模型

`api-profiling` 负责单 TileOp 的 micro-benchmark；TileSim 读取原始标定数据，
把 TTIR 转成 MIR，再由已有成本查询、访存模型和调度器预测整算子时间。
计算使用 `CostModelSuite.TRITON`，不将整算子实测时间用于拟合或选择参数。

## 原始数据与成本重建

标定目录包含两个文件：

| 文件 | 内容 |
| --- | --- |
| `performance_results.csv` | 每次实采的原始窗口耗时；保留采集器的列名与顺序 |
| `case_combinations.json` | CSV 校验和、collection、case/样本映射、TileOp 契约和采集环境 |

采集默认采用 **1 轮、预热 2 次、实采 5 次**；预热不入库。
TileSim 校验 CSV SHA256、样本映射、API 类型、目标硬件和测量契约。
一个目录提供一份标定集，预测使用目录中所有批次和轮次的合格成本。目录内各批次须使用相同的硬件和测量契约。
带 barrier 和不带 barrier 分别建模。每次采集使用本轮的样本、锚点和留出用例独立拟合与质检，再将合格结果按 TileOp 契约汇总。

每个 case 的实采耗时取中位数，得到窗口时间 `T(K,N)`。
`K` 是每轮独立 TileOp 实例数，`N` 是计时窗口内的重复轮数；二者都不是实采次数。
只使用独立实例的训练 case 拟合：

```text
T(K,N) = A + (K×N − 1)×Q + (N − 1)×G
```

| 参数 | 含义 |
| --- | --- |
| A | 单次 TileOp 的完成窗口耗时，含计时边界 |
| Q | 每增加一个独立实例的增量耗时 |
| G | 每增加一轮探测循环的额外开销 |

最小二乘拟合要求 K/N 覆盖足以区分三个参数。若无约束 G 为负，固定 G=0 后重新拟合 A、Q。
只支持 K=1 的模板可声明 `completion_only`：拟合 A 和 `Q+G`，要求包含 N=1 和至少三个观测点；
Q、G 单独保持未知，不虚构吞吐率。锚点必须使用完整拟合。

同批固定的小规模 AddScalar、MulScalar、Mul 锚点估计共同的忙窗口边界：

```text
B = median(A_anchor − Q_anchor)
C = A − B
```

预测使用 C 作为单 TileOp 的完成、结果就绪和输入读占用时间。
同一契约有多次合格标定时，其成本取各次 C 的中位数。精确匹配和 shape 插值都使用这个值，事件中保留各次拟合的来源。
A、Q、G 和 B 保留在拟合模型及匹配依据中；Q 不直接作为结果就绪时间，G 不逐节点累加。
空计时窗口仅保留为诊断值，不替代 B。B 的可迁移性及完成时间等同于就绪时间都是模型假设。
负边界、非正 C、缺少锚点或不可识别的拟合会被拒绝。

质量检查使用训练和独立留出 case：残差阈值 25%，绝对容差 0.002 μs；
样本 P90−P10 相对中位数的抖动，其跨 case P90 不超过 10%。任一必需锚点质检失败时，排除该数据集本轮对应 barrier 模式的全部结果，并记录锚点及失败原因。其他轮次独立质检。普通 TileOp 的质检失败仅排除该 profile。
拟合前先校验各 collection 的计划。barrier 模式定义无效、空计时窗口数量错误或计划缺少必需锚点时，预测报错。有效计划中的单轮拟合失败只排除该轮对应的 barrier 模式并记录原因。计算事件所需的轮次全部被排除时，`predict_ttir` 返回 `missing_calibration`，`predicted_us` 为 `None`，`reason` 汇总各轮失败原因，`missing` 为空字典。
拟合结果缓存在进程内；同一标定目录和 barrier 模式的后续查询复用模型，
原始文件大小或修改时间变化会使文件缓存失效。不另维护手工填写的 A/Q/G 常量表。

## 契约、barrier 与 shape 匹配

契约保留操作、输入输出 dtype、有效 shape、编译 BLOCK、别名、广播/归约结构、
标量取值、舍入及算术属性。兼容的旧契约保留原 key；扩展契约使用 v3 表达完整语义。
注册了 TileOp 或生成了契约，只表示能查询成本，不代表已有合格标定。

新增受支持的算子时，按以下顺序检查映射和标定契约。

1. 在 TTIR 前端核对 `operations.py` 的 `TTIR_OPCODES` 与 `semantics.py` 的操作处理函数。涉及具体 launch 值时，还需检查 `specialization.py` 能否求出下游所需的值。
2. 在后端 `triton/contracts.py` 的 `OPCODES` 注册 MIR TileOp，并确认生成的契约包含实际输入、输出及属性。计算 handler 按此表注册。只有沿用旧标定契约时才扩展 `SUPPORTED`。
3. 在 `triton/interpolation.py` 核对匹配规则。只有能与已有连续逐元素算子共用成本规则时才加入 `POINTWISE`。用对应 TTIR 验证有合格标定时的匹配结果和缺测时的返回状态。

`barrier=True` 表示每次 TileOp 后显式执行 `PIPE_ALL`；False 不额外插入。
两种模式都保留计时窗口的完成同步，分别拟合自己的 B 和 C。
主选或回退到 Triton 计算模型时，handler 按同一规则选取标定模式。直接请求的
`TileOpContext.barrier=True` 或 MIR 的 `pipe_barrier_after=True` 均选取带 barrier 的样本。
对 MIR 中的 `PIPE_V`，该模式使用采集器的 `PIPE_ALL` 完成窗口近似估时。缺少所选模式的样本时报告缺测。
未标记 barrier 的旧数据按 False 读取。独立同步事件仍由调度器处理。

成本查询依次尝试：

1. 合格的精确契约。
2. 保持完整语义的 shape 插值。
3. 已支持的连续逐元素成本族插值或同工作量复用。

兼容层可规范化 v2/v3 表示、单位维度、窗口外 prefix mask，以及普通 FP32 AddScalar/MulScalar 常量。
特殊常量（如 +0、×0、×1、×−1）、dtype、别名、signedness、NaN/fast-math、真实多维结构、
归约和广播方向继续隔离；未知属性不放宽。

插值使用当前目录内同一 barrier 模式的合格端点，以非负权重重建完整几何坐标，
按端点 C 加权；不外推、不按单点比例缩放。同成本族同物理工作量的合格契约等权平均。
没有兼容端点或 shape 超出样本凸包时，返回缺测。

## TTIR 预测

两版 Triton 源码、编译得到的 TTIR、实测结果和预测流水线见 [Add + RMSNorm + Bias 的 sqrt + div 与 rsqrt 对比](../../examples/api/operator_api/ttir_examples/add_rmsnorm_bias/README.md)。

```bash
python scripts/predict_triton.py kernel.ttir --data /path/to/calibration
```

目标硬件默认取自标定数据。需要解析程序 ID、动态循环或标量时，按实际 launch 传入 `--grid` 和 `--bind`。
命令行默认打印状态和预测耗时，可用 `--output outputs/prediction.json` 保存含事件明细的完整结果。
数据依赖的控制流或间接索引通过 `--tensor-inputs inputs.json` 显式提供整数输入。
Python 入口为：

```python
from tilesim import predict_ttir

result = predict_ttir(
    "kernel.ttir", data_dir="/path/to/calibration", target="950PR_9579",
    grid=[4], bindings={"arg4": 256},
)
print(result["predicted_us"], result.get("reason"))
```

直接预测单个 TileOp 时，通过 `TileOpContext.data_dir` 指定标定目录。

处理链路为 `predict_ttir → ttir_to_eng_sim → MIR → planner → evaluator`。
`op_latency_predict` 的普通 ENG 请求沿用原有 TTIR 映射，按请求指定的硬件估时，使用 `input_dict` 绑定动态形状和循环边界。
`predict_ttir` 选择 Triton 标定模型，启用增强解析并校验 TTIR 中声明的硬件目标。`entry`、`grid`、`bindings` 和 `tensor_inputs` 通过这个入口传入。
两种模式都按直接父子关系处理嵌套循环。旧 ENG 曾把三层循环之后的操作重复计入循环体；
这类输入按 TTIR 中实际的执行次数估时。
前端读取操作、常量、shape/BLOCK、源位置、mask 和地址关系，不读取性能库。
已知 launch 上下文可展开有限循环和分支；未知控制条件、索引或不支持的语义明确拒绝。
调度器处理这份 MIR 的计算和搬运事件。每个计算事件由后端构造单 TileOp 契约，先查精确标定，再尝试兼容 shape 插值。

地址计算按其标量/地址依赖处理，不误计为向量 TileOp。常量只在需要驻留操作数、
写回值或 padding 时物化为 Fill。仅插入单位维度的 `tt.expand_dims` 保留依赖并记作零成本视图；
真正扩展元素的 broadcast 仍需成本。其他缺测不会默认为零。

计算事件查询上述 C；load/store 转为 COPY，使用所选硬件（如 `950PR_9579`）的已有带宽曲线。
掩码 load 使用运行时张量 `other` 补值时，可传显式 grid 确定有效 lane。掩码全假时直接复用 `other`，写回已有 UB 张量无需提供其元素值。部分 lane 有效时需要可求值的补值元素。同形状的驻留张量通过 `UB_2_UB` 复制初始化，标量 splat 或扩展元素的张量广播通过对应的 broadcast 初始化。随后从 GM 只搬入有效 lane，并按 TTIR 元素类型合并数据。
非连续访问按连续片段拆分。RAW/WAR/WAW、流水资源竞争、COPY 重叠和缓存均由 TileSim 处理。
同 VEC 资源仍按完整事件串行；整算子 body 时间取最晚事件结束时间，
硬件配置存在 launch 开销时再加该项，不用整算子真值补常数。
返回 cycles 是耗时乘名义时钟频率的换算量，不是直接测得的物理核心周期。

结果包含 `predicted_us`、分流水耗时、搬运字节数和事件 trace。每个计算事件的 `costmodel` 记录实际匹配来源，插值还记录端点与权重。
遇到第一个无法估时的计算事件时，预测停止，`predicted_us` 为 `None`，`missing` 给出该 TileOp 契约，`reason` 说明原因。
CLI 退出码：得到预测值为 0，缺测/不支持为 2，输入或解析错误为 1。

## 使用边界

TTIR 尚未包含最终编译后的 VF 融合边界、物理 UB 分配、全部标量指令和同步。
因此当前结果标记为 `approximation`，不能把单 TileOp 标定完整或合成测试通过视为整算子精度保证。
有实测对照时，应冻结预测后再测原始 kernel，并分别报告完整设备时间和计算窗口，
保持硬件、shape、编译选项及 profiler 口径一致。实测结果不用于调节此模型。
