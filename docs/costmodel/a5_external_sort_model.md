# A5 VF 外排序：VBS32 / VMS4V2

## 适用范围与周期口径

本实现基于 PR #150 的 MoE Gating TopK 描述，目标为 `950PR_9599` 和 `950PR_9579`。
排序直接访问 UB，由 TileSim 调度并计入 VEC 时间，不进入 VFSim；因此不加 VF
启动/结束开销，也不再用 `T.vf` + `VPLACEHOLDER` 表示这部分工作。

周期配置在 `core/config/arc_config/950PR_9599/performance_950PR_9599.yaml`：

| 指令 | 单条指令的周期公式 |
|---|---:|
| VBS32 | `35 + 16 × repeat` |
| VMS4V2 | `41 + 64 × repeat` |

使用用户最新提供的公式，替换此前的单批线性累计和两/三/四路固定费用。
VMS4V2 当前对两、三、四路统一采用该公式；参与归并的组数仍保留在语义和诊断中。
固定项按实际建模的指令条数计入一次，不按每个 repeat 重复收取，也不叠加 VF 开销。
例如 Sort32 的 repeat=2 为 67 cycles，产生两个长度 32 的有序序列，
随后一条 VMS4V2（repeat=1）将它们归并，合计 67+105=172 cycles。

同一归并层、相同源队列长度的多个批次合成一条带 repeat 的 VMS4V2。
不同层、不同源长度或不同参与组数不合并。repeat 超过 255 时拆成多条指令，
每条分别收取固定项。这是完成时间公式，不据此推断独立指令间的发射重叠。

950PR_9579 在 `core/config/arc_config/950PR_9579/950PR_9579.yaml` 的
`performance_models.external_sort` 中使用相同公式。两型号周期数相同，耗时按各自
AIV 频率换算：9599 为 1800 MHz，9579 为 1650 MHz。9579 参数按用户要求复用，
并非独立校准结果。其他 A5 配置缺少模型时明确报错。
对显式传入的 repeat=0 指令仍按公式计入固定项；逻辑上没有生成指令时费用为零。
未校准的 exhausted-suspension 模式明确报错。A2/A3 的原有排序模型不变。

## 调用链与输入

低层 Ascend C API 的 `Sort32` / `MrgSort` 继续下探为 `CceInst`。
`predict_cce_cycles` 在进入 VFSim 分支之前识别 A5 的 VBS32/VMS4V2，查周期表，
按 AIV 频率换算时间。MrgSort 下探保留 `valid_bit`、四个 `element_lengths`
和 suspension 标志，参与归并组数来自 valid_bit，不使用 MoE 的 GROUP_COUNT。

MoE 的输入输出采用交错的 32-bit key/index pairs，不能用输出分离 values/indices
的 radix Sort API 替代。因此增加两个明确的 packed-pairs DSL 入口，复用 SORT /
MRGSORT TileOp 与上述 CCE 计费路径：

```python
# 写在 T.task 内、T.vf 外。count 包含 padding，必须是 32 的倍数。
# pairs 的容量至少为 2 * count 个 32-bit word。
T.compute.sort_pairs(scores, indices, dst=pairs, count=64)

# 从已有有序队列中选择并归并；selection 保存选择索引的计算结果。
# queue_count 是选中的队列数量，不是一次归并指令的组数。
T.compute.merge_pairs(pairs, selection, dst=merged,
                      queue_count=5, queue_length=32)
```

`sort_pairs` 先按 count/32 生成 VBS32 批次，再逐层四路归并。每一层不足四路时，
保留两路或三路的有效组数，周期统一按上述公式；剩下一路直接进入下一层，
不虚构一条单路 VMS4V2。
VBS32 指令的 repeat 超过 255 时拆分。`merge_pairs` 只生成归并树：例如五个队列
需要一次四路和一次两路归并，共 105+105=210 cycles；九个队列先用
一条 repeat=2 的四路归并，再用一条 repeat=1 的三路归并，共 169+105=274 cycles。选择一个队列时没有排序指令费用。

MoE 路径的位置为 `ops/eng/moe_gating_topk/a5/dsl.py`：

- 单组：对专家分数排序。
- 多组：分别排序各组，再排序组分数及选中的组索引，最后归并选中的有序队列。
- Hash 路径：沿用查表路径，不添加排序费用。

## 依赖、trace 与当前限制

两个入口具有显式 UB 读写 effects。`merge_pairs` 同时读取完整 pairs buffer 和
selection buffer，保留“前一 VF 产生数据/索引 → 排序 → 后一 VF 消费结果”的依赖。
不执行比较，也不解析 selection 中实际的专家组编号，采用整个缓冲区的保守依赖。
MoE 排组索引时沿用 `Sort<float>` 对非负 32-bit 索引位模式的描述；不据此宣称
这个入口实现了通用有符号整数的数值排序。

trace 中排序阶段显示为独立的 `sort` / `mrgsort` 事件；这些事件不是 VF。
事件的 costmodel 元数据 `external_sort_instructions` 列出指令、repeat、归并组数、
归并层、源队列长度、startup_cycles/cycles_per_repeat 及阶段内的 start_cycle/end_cycle，便于核对累计周期。
这是一个排序阶段内的指令计费明细，不是 CAModel 的实际发射流水图。

本次只补上排序指令费用，没有伪造完整 SDK 时间：

- 归并树是逻辑排序展开，尚未逐条对齐该 MoE 编译产物的动态指令序列。
- 标量指针计算、根据索引选取地址、SDK 工作区拷贝、单路 carry 的实际搬运未计费。
- 周期公式及其对不同归并组数、队列长度的适用范围仍需与目标 case 的测量核对。
- 不使用这些数值推断跨排序指令的流水重叠或 UB bank 冲突。

上述范围保存在 `timing_scope` / `unmodeled_work` 元数据中。移除排序 placeholder
不等于整个 MoE 已完成数值执行验证或机器码对齐；其他不支持的 VF 指令仍保留诊断。

## 验证

安装 PR 的 requirements-vfsim.txt 对应 wheel 后，在仓库根目录执行：

```bash
python -m pytest -q \
  tests/ut/core/backend/tile_op_costmodel/test_a5_external_sort.py \
  tests/ut/core/backend/tile_op_costmodel/test_sort_gather_apis.py \
  tests/ut/core/backend/tile_op_costmodel/test_a5_rearrange_calibration.py \
  tests/ut/ops/engineering_model/test_moe_gating_topk_functional.py
```

覆盖单批/多批/零批周期、两/三/四路及多层归并、VFSim 不被排序调用、缺少配置、
unsupported suspension，以及 MoE 单组/多组/Hash 的完整预测和 trace。
