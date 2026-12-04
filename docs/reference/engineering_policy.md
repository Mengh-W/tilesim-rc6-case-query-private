# 工程仿真运行策略

`EvalConfig` 从随包分发的 [engineering.yaml](../../core/config/engineering.yaml) 读取 `copy_overlap`、`strict_costmodel_status` 和 `l2_cache`。缓存容量、相联度、物理带宽曲线及共享 HBM 的容量在架构配置中设置。实际生效的策略可查 `tuning_result["engineering_policy"]`。

## 选择 L2 和调度策略

工程仿真默认启用 SDCM，`l2_cache.shared_mode` 为 `representative`，`copy_overlap=True`，`strict_costmodel_status=False`。从服务 API 传入 `extra_param.l2_cache` 可以覆盖 L2 策略，旧的顶层 `use_l2_sdcm` 字段会触发校验错误。直接构造底层配置的示例如下。

```python
from core.common.backend_config import EvalConfig

EvalConfig(l2_cache={"model": "off"})
# replay 用于未配置 shared_hbm 的硬件
EvalConfig(l2_cache={"shared_mode": "replay", "shared_max_seconds": 3.0})
```

字典覆盖指定字段，其余值继承 YAML。显式传入完整 `L2CachePolicy` 时使用该策略对象。配置在构造 `EvalConfig` 时解析，序列化和复制会保留 `model_source`。取值 `engineering_default` 表示继承工程默认值，THEO 评估会关闭该 L2 模型；`explicit` 表示调用方显式选择，THEO 收到显式 SDCM 会报错。修改已解析的模型或共享模式时同步设置 `model_source="explicit"`。

`l2_cache.on_unsupported` 控制缺少 SDCM 硬件参数、物理访存描述或必要曲线时的处理方式。

- `"off"` 是工程 YAML 默认值。用新的 evaluator 按 L2-off 重新评估，避免复用部分 SDCM 历史。在 `tuning_result["l2_cache"]` 中查 `status=unsupported`、`effective_model=off` 和原因。
- `"error"` 是直接构造 `L2CachePolicy` 的默认值，会抛出错误。严格模式也会抛出错误。costmodel 内部异常和 VF 错误仍按各自的错误路径报告。

## COPY 的完成时间与服务时间

`copy_overlap=False` 时，同一搬运资源按完成顺序串行调度。启用 overlap 后，同一资源上相邻搬运事件的顺序约束可在前一请求发出时释放，服务队列仍按 FIFO 处理。RAW、WAR、WAW、显式同步和通道依赖均等待相应完成事件。适用的指令有 COPY、DATA_COPY、DATA_COPY_PAD、FIXPIPE 和 LOAD_DATA。[调度实现](../../core/backend/evaluation/copy_overlap.py)

| 带宽曲线 | 每条物理请求的服务时间 `S` |
| --- | --- |
| 普通曲线 | 设原 burst 长度为 `L`、`h = floor(L/2)`，其余参数保持相同。由完成时间 `T` 估算 `S = (T(L) - T(h)) / (1 - h/L)` 并取上限 `T(L)`。`L ≤ 1` 或估值非正、非有限时使用全部完成时间。 |
| `percore_gated_quantized_latency_v1` | 曲线显式包含量化搬运项和附加延迟。每核物理字节数为 `D`、量化步长为 `q` 字节、速率为 `B` GB/s 时，搬运项为 `q × ceil(D/q) / B` ns。服务时间取搬运项，附加延迟保留在完成时间中。核数插值、指令专用曲线和带宽缩放沿用架构配置。 |

GM 读按 L2 命中概率合并 HIT 与 MISS 路径。若其中一路使用 gated 曲线，分别求出两路服务时间再按概率加权。包含多条物理搬运的指令逐条做拆分，并保留指令其余成本；缺少物理描述的普通 COPY 保留整个完成时间作为服务时间。[带宽模型实现](../../core/arch/performance/bandwidth.py)

COPY overlap 假设发射间隔为零、在途请求数无上限。服务时间拆分和多核吞吐仍需独立硬件验证。启用 overlap 或 SDCM 会按全核事件图调度，关闭 fast mode、critical-core-only 和 subtask profile replay，可能增加主机开销。

配置了 `bandwidth.shared_hbm` 的硬件要求 `copy_overlap=True`，关闭时评估入口报错。严格成本模型检查（`strict_costmodel_status=True`）要求 `copy_overlap=False`，因此只能在未配置共享 HBM 的硬件上启用。[评估入口](../../core/backend/evaluation/engine.py)

## 共享 HBM 调度

架构的带宽配置通过 `shared_hbm` 启用共享调度。内置 `950PR_9579` 默认启用。任务需要映射到明确的 `cv_group`。同时开启 SDCM 时使用 `shared_mode="representative"`，实际访问按发出顺序更新 L2 状态。该架构的 L2 有效容量为 128 MiB。[950PR 全核共享带宽模型](../development/shared_hbm.md)

- `scope=all_groups` 下，各工作核各计一次自身流量。调度器先按组内读写资源池的上限分配带宽，再按需求比例分配芯片 HBM 的总容量 `capacity_GBs`。上限以十进制 GB/s 计。请求到达或分支完成时重新分配，启动和依赖等待期间不占用带宽。
- GM 读只有未命中字节占用 HBM。显式 GM 写按配置的 `write_l2_hit_probability` 拆分到 L2 和 HBM 两个写池。`950PR_9579` 默认各占 50%，两条分支均完成后才释放后继依赖。只有 HBM 分支占用芯片 HBM 额度。该比例是写入计时假设，SDCM 的命中统计另行计算。[写入分支与完成条件](../development/ub_store_hit_miss.md)
- GM 搬运需要 costmodel 提供物理 `transfer_instructions`。GM 到 GM 应表达为读入本地存储再写回 GM。缺少描述的复合 GM 搬运或直接的 GM 到 GM 描述会在共享调度时报错，关闭 SDCM 后仍需满足这两项要求。[共享 HBM 实现](../../core/backend/evaluation/shared_hbm.py)

## 读 trace 和汇总结果

trace 的 `start/end` 表示请求发出和完成，可以互相重叠。`copy_pipeline` 单独记录启动延迟、排队等待、服务起止时间和服务时长。计算执行单元忙时与 cycles 时使用服务段；启用共享 HBM 后，服务段包含带宽争用的影响。端到端延迟取最后一个事件的完成时间。可在 `tuning_result["copy_overlap"]` 核对调度假设，在启用共享 HBM 的运行中由 `tuning_result["shared_hbm"]` 核对流量。[共享调度回归](../../tests/ut/core/backend/evaluation/test_shared_hbm.py)
