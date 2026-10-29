# CV Pipe 建模说明

本文档固化工程可达模型中的 CV 通信规则，适用于 `1 AIC + 2 AIV` 核组结构下的 AIC/AIV 生产消费流水。

## 为什么不用裸 workspace copy

旧写法常见模式是：

```python
T.copy(aic_result, workspace[...])
T.copy(workspace[...], aiv_local)
```

这种方式只能让依赖分析通过 GM region 猜出 RAW/WAR/WAW 顺序，缺少三个关键信息：

- producer/consumer token。
- channel 容量与背压。
- fanout，例如 AIC 生产一次、AIV0/AIV1 各消费一次。

因此跨 CV task 的中间结果必须使用 `QueuePipe` 或 `BroadcastPipe`。

## Pipe 选择

| 场景 | 推荐 API | 说明 |
| --- | --- | --- |
| 一个 producer，一个 consumer | `T.QueuePipe` | FIFO token，消费后释放 |
| 一个 producer，多个 consumer | `T.BroadcastPipe(fanout=n)` | 每个 consumer pop 一次后释放 |
| 多个 producer 汇成一个 token | `T.QueuePipe(producers=n)` | consumer 等待 producer 数满足后才可运行 |
| 仅同步，不产生搬运事件 | `T.QueuePipe` / `T.BroadcastPipe` | 用于 UB/L1 常驻状态或纯 token |
| 需要建模 workspace 搬运 | `T.Pipe(...); pipe[...]` | `T.copy` 生成真实 workspace 读写事件，`push/pop` 只表达同步 |

## 标准模式

producer：

```python
pipe = T.Pipe("workspace_s", shape=(BM, BN), dtype="float32",
              capacity=2, bind="same_cv_group")

with T.task("qk", grid=(tiles,), core_type="AIC") as i:
    s_l0c = T.alloc.l0c((BM, BN), "float32")
    ...
    T.copy(s_l0c[0:BM, 0:BN], pipe[0:BM, 0:BN])
    pipe.push(token=i)
```

consumer：

```python
with T.task("softmax", grid=(tiles, 2), core_type="AIV") as (i, lane):
    pipe.pop(token=i, consumer=lane)
    s_ub = T.alloc.ub((BM // 2, BN), "float32")
    T.copy(pipe[0:BM // 2, 0:BN], s_ub)
```

## Fanout 与 producers

AIC push 一次、AIV0/AIV1 各 pop 一次：

```python
pipe = T.BroadcastPipe(capacity=2, fanout=2, bind="same_cv_group")
pipe.push(token=token, value=data)
pipe.pop(token=token, consumer=0, ...)
pipe.pop(token=token, consumer=1, ...)
```

多个 producer 写入同一逻辑 token，consumer 等待全部完成：

```python
pipe = T.QueuePipe(capacity=1, producers=n_s2, bind="same_cv_group")
pipe.push(token=i)
pipe.pop(token=i)
```

第一版只表达同步和搬运时间，不隐含 reduce/accumulate 语义。如果多个 producer 写同一 pipe workspace，算子 DSL 必须通过 copy slice 明确说明这是覆盖、拼接还是后续归约。

## 检查清单

- 跨 `AIC` / `AIV` task 的中间 GM tensor 是否都通过 `push/pop` 建模。
- `bind="same_cv_group"` 是否符合 producer 和 consumer 的 CV group 关系。
- AIV 双 lane 消费是否设置了 `fanout=2` 和稳定 `consumer=lane`。
- `pipe[...]` 是否只作为 copy 地址使用；跨 task 顺序是否全部由 `push/pop` 表达。
- smoke 结果中 `tuning_result["channel_actions"]` 是否包含预期 channel。
