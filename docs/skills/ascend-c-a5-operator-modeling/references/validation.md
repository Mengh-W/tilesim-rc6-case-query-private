# 验证与性能对比

## 从入口验证分支

从分支矩阵中各取一个能保留原调度的最小 case，使用模型对外的 Wrapper 或注册入口。可以先用固定阶段耗时检查时序，再用目标配置和实际成本后端检查预测。两次运行的断言不同。

| 对象 | 输入如何选 | 看什么结果 |
| --- | --- | --- |
| 输入分派 | 各支持的 dtype/layout/可选输出、host 阈值两侧、拒绝组合。既有 formal 又有 dict 入口时从两端输入同一 case。 | 校验、tiling key、动态符号、选中 DSL、输出 shape、核映射与分支矩阵一致。拒绝例命中预期原因。 |
| 工作量与访存 | 整块和尾块、单 tile 和多 tile、存在时的空分区或空输入。 | 从源码公式推导 task、MMAD/VF/DMA 次数和每条路径字节，与绑定后的事件、操作数和成本请求对照。数值正确性另用可执行参考检查。 |
| 缓冲和依赖 | tile 数超过槽深，覆盖回绕。多 lane 时分别取满组和尾组。 | 按核、tile、token、槽、物理读写区间对齐。消费者在生产完成后读取，同槽下一轮首写不早于所有旧读者的结束时间。检查不同槽能否按源码预取，最终输出是否等齐分片。 |
| 性能覆盖 | 对声明支持的每一计算分支运行 `op.run()`，核对 Ascend C handler 和真实 VF 后端。 | 查 `result._diagnostics["costmodel"]` 中的 `status`、`fallbacks`、`placeholders`。对 `partial` 列出遗漏阶段和次数，对 `unsupported` 验证拒绝原因。 |

在代表分支的测试中，可在内部调用点 `duration_provider.predict_tileop_with_selection` 记录实际请求的 `op_name`、`tile_op.attrs`，例如 DataCopyPad 的 `overload` 和 `block_len`。继续调用原 dispatcher，从返回的 `metadata` 核对 `arch`、`used_suite`、`version`、`status` 和 `fallback`。诊断中的 `status` 只汇总非 `real` 项。对预期计时却缺失或为零的调用，结合请求异常、事件记录及诊断原因确认漏计范围。[实际成本请求](../../../../core/backend/evaluation/duration_provider.py#L515-L535) · [诊断记录条件](../../../../core/backend/evaluation/event_recording.py#L94-L101)

**如何检查只有一个有效 key 的尾块？** Lightning Indexer 在 FP16、4 个 query、8 个 head、129 个 key 的回归中，第二个 key tile 只剩一行。GM→L1 读 256 B（128 个 FP16），L1→L0B 的指令按 16 行对齐，读 4096 B。MMAD 输出尺寸为 `(32, 1)`，FIXPIPE 写 1024 B。把所有阶段的列数统一截成 1，或者统一扩到整 tile，都会使部分成本出错。验证时分别断言各段的源/目的切片、指令尺寸和字节数。该组数值适用于此算子和 case。[PR #158 尾块检视](https://github.com/tilesim/tilesim/pull/158#discussion_r4737234411) · [对应回归](../../../../tests/ut/ops/engineering_model/test_lightning_indexer_functional.py)

在仓库根目录可以直接复查这两个已有用例。把新模型的验证落在它自己的测试文件里。

```bash
python -m pytest -q tests/ut/ops/engineering_model/test_lightning_indexer_functional.py::test_cube_transfer_sizes_on_last_key_tile
python -m pytest -q tests/ut/ops/engineering_model/test_lightning_indexer_functional.py::test_query_l1_wrap_waits_for_both_split_m_readers_on_each_core
```

### 导出和读取 trace

选一个实际经过搬运、计算和交接的分支。在 `OperatorInput` 使用的 `OperatorExtraParam.output` 上设置 `OutputOptions` 后运行，目录按 case 区分。若算子有自己的参数子类，在该对象上保留原有 attrs。下面的片段假定 `op` 已构造且 `op.op_input.param` 已设置。

```python
from core.pipeline.basic_operator import OutputOptions

op.op_input.param.output = OutputOptions(
    output_dir="output/lightning_indexer/tail",
    export_chrome_trace=True,
    export_event_trace=True,
    export_diagnostics=True,
)
result = op.run()
```

用 `trace.json` 在 Chrome/Perfetto 查看各引擎的事件。导出的 `events.json` 提供 `predecessors`、`start` 和 `end`，适合检查直接依赖和起止时间。导出器省略了绑定后的 `reads`、`writes`，公开返回的 `OperatorResult` 也没有 `.events`、`.timings` 字段；逐笔核对物理区域时使用下面的执行计划入口。后端状态见 `diagnostics.json`。[输出选项](../../../../core/pipeline/basic_operator.py) · [导出实现](../../../../core/common/artifact_export.py)

**检查同槽覆盖。** 用算子实际的 tiling 符号、核数和 `core_mapping` 构建执行计划，传给 `EventEvaluator(retain_events=True)`。从 `run_func(func)` 返回的 `events` 取 `event.reads`、`event.writes`，从 `timings[event.id]` 取起止时间。下面的 Lightning Indexer 用例有两个 CV 组，各处理三个 query group，依次写 L1 槽 0、1、0。测试 helper 使用固定阶段耗时，并按 task 的 grid 坐标返回 `(timing, region)`。可在仓库根目录运行。[构建执行计划](../../../../tests/ut/ops/engineering_model/test_lightning_indexer_functional.py#L549-L581) · [按 grid 提取读写区间](../../../../tests/ut/ops/engineering_model/test_lightning_indexer_functional.py#L650-L660)

```python
from core.common.entity import CoreUnit
from tests.ut.ops.engineering_model.test_lightning_indexer_functional import (
    _run_pipeline, _workspace_accesses,
)

bound = _run_pipeline(24, 129, 64, causal=3, cores=2, durations={CoreUnit.AIC_MTE1: 32.0})
writes = _workspace_accesses(bound, "li_query_l1", "li_load_query", write=True)
reads = _workspace_accesses(bound, "li_query_l1", "li_load_operands")
for cv, group in enumerate((0, 3)):
    first, prefetch, reuse = [writes[0, group + i][0] for i in range(3)]
    assert [(r.attrs["cache_cv_group"], r.attrs["workspace_slot"])
            for _, r in (first, prefetch, reuse)] == [(cv, 0), (cv, 1), (cv, 0)]
    assert first[1].storage_key == reuse[1].storage_key != prefetch[1].storage_key
    last_reads = []
    for part in range(2):  # 两个 Split-M 读者分别读取旧 tile 的一部分
        accesses = reads[0, group, 0, part]
        assert all(r.storage_key == first[1].storage_key for _, r in accesses)
        last_reads.append(max(t.end for t, _ in accesses))
    assert prefetch[0].end < max(last_reads) <= reuse[0].start
```

固定槽跨 token 复用时，按绑定域、物理槽和旧 token 找齐全部读者，断言新 token 的首写开始时间 ≥ 这些读者最后一读的结束时间。首写只覆盖半槽时也要等整槽释放。例如将共享 L1 示例的两个读者分别绑定到 `[0:16)`、`[16:32)`，固定耗时下两者在 3.0、4.0 读完；即使新 token 只先写 `[0:16)`，首写也要到 4.0 才能开始。[共享 L1 示例](dsl_modeling_examples.md#两个-bmm-共用一份-l1-tile) · [同槽两个读者的回归断言](../../../../tests/ut/ops/engineering_model/test_lightning_indexer_functional.py#L808-L822)

检查两笔具体内存访问之间的读写冲突时，再用 `region.offsets` 和 `region.sizes` 判断区间是否重叠。Lightning Indexer 示例的最后一条断言同时验证了另一物理槽可以提前预取。

启用 COPY overlap 时，Chrome trace 中的 COPY 起止时间覆盖请求发出到完成，包含启动延迟和排队等待。核对引擎忙时，读 `result.resource_busy_time` 中对应的资源键，例如 `aiv_mte2:cv0:lane0`。逐笔复核时，在 `events.json` 中筛选相同的 `resource_id`，对各笔 COPY 的 `copy_pipeline.service_start_us` 到 `copy_pipeline.service_end_us` 取区间并集，单位为微秒。[COPY 计时实现](../../../../core/backend/evaluation/copy_overlap.py)

### 全芯片与关键核 trace

统计全芯片工作量时，使用 `fast_mode=False` 并保留 trace。先按执行计划列出有任务的 CV 组，再与 trace 中有资源事件的 `cv_group` 集合对照；组覆盖完整后，按物理核统计执行目标指令的核数和每核指令次数。快速运行可查 `result._diagnostics["fast_mode"]`，若 `enabled=True` 且 `critical_core_only=True`，该 trace 只覆盖 `selected_cv_group`，统计结果也限于该组。[关键组筛选逻辑](../../../../core/backend/evaluation/evaluator.py#L222-L237)

例如在 `950DT_9582` 上以 4 AIC、8 AIV 运行 `uneven_cube`，关闭 L2 和 `copy_overlap`。在 `result.trace` 中筛选 `event["op"] == "mmad"` 的事件，按 `event["cv_group"]` 计数。完整 trace 覆盖 CV 组 0–3，其中组 0、1、2 分别执行 1、2、3 条 MMAD，共 3 个 AIC、6 条 MMAD。相同输入启用 `fast_mode=True` 后只保留组 2，得到 1 个 AIC、3 条 MMAD。[uneven_cube 工作量定义](../../../../tests/ut/core/backend/evaluation/test_allgroup_cube_statistics.py#L15-L27)

## 用同一 case 定位偏差

冻结修改前后的 shape、dtype、attrs、实际索引、tiling、目标硬件、核数、频率、成本后端版本及 fast mode/L2/拟合配置。保留两侧运行命令、原始产物和失败项。CAModel 的逐核指令及 trace 提供模拟参考。`msprof op` 的真机单算子采集提供硬件参考。标明来源、计量单位、是否包含 launch/排队，以及逐核指标的聚合方法。参考字段缺失或口径无法对齐时填 `N/A`。

| 顺序 | 同一 case 比什么 | 首次出现差异时先查 |
| --- | --- | --- |
| L0 输入、L1 tiling | 公开参数、可达分支、key、blockDim、tile 和循环因子 | Wrapper、host guard 和 tiling |
| L2 拓扑 | 启动核和实际计算核、task/subtask、CV group、lane | 执行计划与 trace 的 CV 组覆盖、grid、core mapping、空闲核行为 |
| L3 指令 | 在相同的核与 CV 组范围内，按 tile 和阶段对齐动态 MMAD、VF、搬运指令 | DSL 展开、尾块、编译后的 VF 边界。一个 DSL copy 可能对应多条 MTE 指令。 |
| L4 访存 | 各层级的有效字节、padding、重复搬运与复用 | 源/目的切片、stride、缓冲容量与物理地址 |
| L5 依赖 | RAW/WAR/WAW、token 和资源等待、预取及回绕 | 读写区域、最后一个读者、发射间隔与完成延迟 |
| L6 时间 | 同频的单阶段 cycles、逐核 busy、kernel wall time | 前面各项解释一致后，再查该阶段的成本或资源参数 |

每轮选一个能解释主导偏差的原因，在改动前写明预期影响的量，例如“第二个 tile 的 L1→L0B 字节应增加，MMAD 的有效 N 保持为 1”。用同一输入复查该量，再回归相邻分支。结构正确而总耗时误差变大时，保留这项结果，继续检查其他阶段。

## 交付可复现的结果

列出源码与配置、分支覆盖、修改位置、运行命令，以及代表 case 的 trace 和对照结果。有前后对比时逐 case 给出参考、before、after、状态和误差。参考值为正且计时口径一致时，带符号误差为 `(预测 / 参考 - 1) × 100%`。成对 MAPE 仅使用两侧均有同一完整指标的 case，并给出样本数。把新增可预测、局部预测、失败和退化逐项列出。用独立参考设定校准阈值，在独立 case 上检验适用范围。

| 可以声明的结果 | 所需证据 |
| --- | --- |
| 分支功能完成（`functional complete`） | 声明范围内的分支数据流、必需计算、实际入口和回归均已覆盖。 |
| 结构已验证（`structurally validated`） | 同一 case 的 L0–L5 有独立参考支持。只有源码时报告已核对的结构和剩余缺口。 |
| VF 源码模型或编译对齐（`source-only` / `compiled-aligned`） | 后者需要目标二进制、VF 边界和指令证据，以及适用的 dtype/tiling/编译条件。[VF 验收](vf_semantic_alignment.md) |
| 对齐模拟器或已做硬件校准（`simulator-validated` / `hardware calibrated`） | 前者给 CAModel 或相应模拟参考，后者给真机实测、指标口径和独立回归阈值。 |
