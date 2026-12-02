# 工程仿真运行策略

配置最外层直接包含 `copy_overlap`、`strict_costmodel_status` 和 `l2_cache`，不使用 `schema_version` 或 `evaluation` 包装层。

默认策略由随安装包分发的 `core/config/engineering.yaml` 提供，与当前工作目录无关。架构 YAML 继续保存缓存容量、相联度和带宽曲线。

工程仿真默认启用 SDCM（`l2_cache.model: sdcm`），共享模式为 `representative`，COPY overlap 开启，strict 关闭。`l2_cache.on_unsupported` 控制能力不完整时的行为：

- `"off"`（工程 YAML 默认值）：缺少 SDCM 硬件参数、物理访存描述或必要曲线时，从全新的 evaluator 重新执行 L2-off 路径，结果记录 `tuning_result.l2_cache.status=unsupported`、`effective_model=off` 和具体 `reason`。不填造命中率，也不把部分 SDCM 状态与后续估值混用。
- `"error"`：直接报错，适合要求完整 L2 建模的校准工作。直接构造 `L2CachePolicy` 时采用这一严格默认值。

costmodel 自身错误、VF 不支持或严格模式错误不会被这个选项吞掉。该兼容路径保证既有入口不被未支持的 L2 能力阻断，并不表示相应目标已经具备准确的 L2 预测能力。

`OperatorPredictRequest` 不再包含 `use_l2_sdcm`，服务 API 也不再转换或选择 L2 模型。调用服务时无需传任何 L2 开关即可使用工程默认策略。旧的顶层字段已移除；字典请求中只要出现 `use_l2_sdcm`（包括 False/None）就明确报错，不再静默忽略或提供兼容语义。需要迁移到 `extra_param.l2_cache`，或删除该字段以继承默认策略。

公共配置层 `EvalConfig` 统一读取并校验默认策略。需要底层覆盖时，可传：

```python
EvalConfig(l2_cache={"model": "off"}, copy_overlap=False)
EvalConfig(l2_cache={"shared_mode": "replay", "shared_max_seconds": 3.0})
```

字典按字段覆盖 YAML；未提供字段继承默认值，显式 False/off 生效。传入完整 `L2CachePolicy` 则使用该完整策略。`OperatorExtraParam` 只携带可选覆盖，在公共配置层统一解析，不能提前补齐默认值。

配置在创建 EvalConfig 时解析成完整值，后续 evaluator/costmodel 不读 YAML。对已解析配置进行 deepcopy 或 dataclasses.replace，不重新丢失已选策略。L2 默认值以显式 `model_source` 字段保留来源信息并参与序列化：THEO 不应用继承的工程 L2 默认值，而显式请求 SDCM 仍报错。

严格模式与实验性 COPY overlap 同时开启时仍报错。配置合并不会为了通过校验而自动关闭模型。

每次工程评估的 `tuning_result.engineering_policy` 记录请求的 L2 模式、共享模式、预算、overlap 和 strict。修改 YAML 会影响之后创建的配置；已经创建的配置不变。生产运行期间应使用固定的配置文件版本。

本配置仅提取上述运行策略，不迁移 GEMM 搜索、向量链模型等其他选项，也不将指令语义变成可调参数。


## 配置来源与序列化

`L2CachePolicy.model_source` 显式区分 `explicit` 和 `engineering_default`，取代隐藏的策略子类。直接构造策略默认是 `explicit`；EvalConfig 从工程 YAML 继承 model/shared_mode 时记录 `engineering_default`。字典序列化会保留该字段，因此 `EvalConfig(**asdict(config))` 不改变 THEO 的行为：继承的工程模型在 THEO 中关闭，显式请求的 SDCM 仍报错。调用方改写已经解析的 model/shared_mode 时，应同时将 model_source 设为 `explicit`。

配置了 `bandwidth.shared_hbm` 的硬件要求 `copy_overlap=True`。例如使用内置 950PR 9579 时，显式传入 `False` 会在评估入口报错。其余硬件可以通过 `copy_overlap=False` 关闭重叠调度。

COPY overlap 是默认开启的实验性近似。完整事件图调度会关闭 fast mode、critical-core-only 和 subtask profile replay，可能增加主机运行开销。模型的 issue/service 参数及多核吞吐仍需独立硬件验证。
