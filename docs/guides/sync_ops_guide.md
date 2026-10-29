# 同步操作使用文档

## 概述

tilesim 中有三种同步原语，用于协调同一核内不同计算单元（AIC/AIV pipe）之间或不同核之间的执行顺序：

| 原语 | 场景 |
|------|------|
| `set_flag` / `wait_flag` | AIC ↔ AIV 单向握手、跨核同步 |
| `barrier` | 同一 pipe 内强制刷新（插入同步点） |

---

## 一、前端写法

### 1.1 `set_flag` / `wait_flag`

```python
# 典型模式：AIC Stage1 完成后通知 AIV Stage2

# --- Stage 1（AIC）结束时发信号 ---
T.TileOp.set_flag(config={
    "flag_id": T.str_con('ffn_relu_', i),   # 全局唯一标识，对应 wait_flag
    "src_unit": CoreUnit.AIC_FIXPIPE,        # 哪个 pipe 完成后发送信号
    "dst_unit": CoreUnit.AIV_MTE2,           # 哪个 pipe 在等待（用于 wait 侧 pipe 定位）
})

# --- Stage 2（AIV）开始时等待信号 ---
T.TileOp.wait_flag(config={
    "flag_id": T.str_con('ffn_relu_', i),   # 与 set_flag 相同的 flag_id
    "src_unit": CoreUnit.AIC_FIXPIPE,        # 与 set_flag.src_unit 一致
    "dst_unit": CoreUnit.AIV_MTE2,           # 本侧等待的 pipe
})
```

**语义**：`set_flag` 等价于声明 `src_unit` pipe 上的最后一个 op 已完成；`wait_flag` 等价于声明 `dst_unit` pipe 必须在对应 `set_flag` 之后才能继续执行。

**规则**：
- `flag_id` 在同一算子内全局唯一；多核场景下用 `T.str_con('prefix_', i)` 拼接核号加以区分。
- `src_unit` / `dst_unit` 必须是 `CoreUnit` 枚举值（backend 内部会将字符串形式自动转换）。
- `set_flag` 必须在对应 `wait_flag` 之前出现（按 op 展开顺序）。

### 1.2 跨核同步（`block_` 前缀）

```python
# 跨核同步：flag_id 以 "block_" 开头，dst_unit 为 None
T.TileOp.set_flag(config={
    "flag_id": "block_stage2",
    "src_unit": CoreUnit.AIV_MTE3,
    "dst_unit": None,               # 跨核等待不指定 dst_unit
})

T.TileOp.wait_flag(config={
    "flag_id": "block_stage2",
    "src_unit": CoreUnit.AIV_MTE3,
    "dst_unit": None,               # wait 侧会阻塞本核所有同类型 pipe
})
```

**语义**：`dst_unit=None` 且 `flag_id` 以 `block_` 开头时，wait_flag 会阻塞本核所有与 root_task 相同 core_type 的 pipe，直到其它核的 set_flag 执行完成。backend 会迭代收敛（最多 10 轮）来处理跨核时序依赖。

### 1.3 `barrier`

```python
T.TileOp.barrier()
# 或指定 barrier 作用的 pipe
T.TileOp.barrier(config={"barrier_unit": CoreUnit.VEC})
```

**语义**：在指定 pipe 上插入一个同步点。该 pipe 上所有在 barrier 之前的 op 完成后，barrier 才结束；barrier 结束后，该 pipe 上的后续 op 才能开始。是 pop 语义（每个 barrier 只消费一次）。

### 1.4 `flag_id` 命名约定

| 场景 | 推荐命名 |
|------|---------|
| AIC→AIV 单向握手 | `ffn_relu_0`, `attn_softmax_1` |
| AIV→AIC 单向握手 | `ffn_mm2_0`, `ffn_mm2_1` |
| 跨核全局屏障 | `block_stage2`, `block_reduce` |

---

## 二、后端处理

backend 使用 `by_predecessor_pipeline` 评估引擎，核心思路：**所有同步语义都转化为前驱关系（predecessor），评估引擎只做 `start = max(pred.end)`，不感知同步细节**。

### 2.1 整体流程

```
sub_task_list
      │
      ▼
build_predecessors()          ← Phase 1
  ├── PipeTracker              （每条 pipe 的最后一个 op）
  ├── SyncTracker              （flag 和 barrier 的前驱注册）
  └── TensorRegionRegistry     （张量 RAW/WAR/WAW 依赖）
      │
      ▼
list[ScheduledOp]              （每个 op 带 predecessors 列表）
      │
      ▼
schedule_and_evaluate()       ← Phase 2
  start = max(p.end for p in predecessors)
  duration = costmodel(op)
  end = start + duration
      │
      ▼
OperatorResult                 （latency, component times, trace）
```

### 2.2 PipeTracker

**职责**：追踪每条 `(CoreUnit, core_idx)` pipe 上的最后一个 `ScheduledOp`；内部处理互斥组（mutex）。

```
PipeTracker
  ├── update(units, core_idx, sop)           → 更新 pipe 的最后 op
  └── get_predecessors(units, core_idx)      → 返回各 pipe 的最后 op（含 mutex merge）
```

**Mutex 合并**：当两个 pipe 互斥（如 AIC_MTE1 和 AIC_MTE2），`get_predecessors` 返回二者中 `end_time` 更大的那个，从而保证真正的流水线冲突被捕获。

### 2.3 SyncTracker

**职责**：将 SET/WAIT_FLAG 和 BARRIER 转化为前驱关系。

```
SyncTracker
  ├── process_barrier(unit, core_idx, sop, pipe_tracker)
  │     → barrier.predecessors = pipe 的当前最后 op（pop 语义，一次性）
  │
  ├── process_set_flag(flag_id, src_unit, core_idx, sop)
  │     → 注册 flag → SET_FLAG ScheduledOp 的映射
  │
  └── get_wait_predecessor(flag_id, src_unit, core_idx, sub_task)
        → 返回对应的 SET_FLAG ScheduledOp 作为 WAIT_FLAG 的前驱
```

**跨核同步收敛**：`block_` 前缀的 flag 需要迭代收敛。`eval_by_predecessor.py` 最多迭代 10 轮，每轮 `build_predecessors` → `schedule_and_evaluate`，直到各核的 SET_FLAG 时间不再变化（误差 < 1e-6）。

### 2.4 TensorRegionRegistry

**职责**：基于张量地址区域（name + offset + shape）识别 RAW/WAR/WAW 依赖，为不同 SubTask 之间的数据依赖建立前驱关系。

三层查找：
1. **Layer 1**：精确哈希 `(raw_name, tuple(offset))` → O(1)
2. **Layer 2**：`DimIntervalIndex` 逐维度区间索引 + 二分搜索
3. **Layer 3**：`TensorEntity.overlaps_with()` 几何重叠验证

**注意**：每个 core 维护独立的 `TensorRegionRegistry`，避免本地 buffer（UB/L1/L0）同名导致跨核虚假依赖。

### 2.5 build_predecessors 中各 op 的前驱构建规则

| Op 类型 | 前驱来源 |
|---------|---------|
| 普通 compute op | ① pipe 前驱（含 mutex）② barrier 前驱（pop）③ 输入张量 RAW ④ 输出张量 WAR ⑤ 输出张量 WAW |
| `SET_FLAG` | pipe 前驱（src_unit 对应的 pipe 最后 op）|
| `WAIT_FLAG` | ① 对应 SET_FLAG op ② dst_unit pipe 前驱 |
| `WAIT_FLAG` (block_) | 其他核的 SET_FLAG（跨核）+ 本核所有 pipe 前驱 |
| `BARRIER` | 当前 barrier_unit pipe 的最后 op |

### 2.6 ScheduledOp 结构

```python
@dataclass
class ScheduledOp:
    op: OpEntity             # 原始 op
    sub_task: SubTaskEntity  # 所属 SubTask（含 core_idx）

    # Phase 1 构建
    predecessors: list[ScheduledOp]

    # Phase 2 计算
    start_time: float   # = max(p.end_time for p in predecessors)
    duration: float     # = costmodel(op)
    end_time: float     # = start_time + duration
    core_units: list[CoreUnit]
```

### 2.7 与 by_rule_pipeline 的差异

| 维度 | by_rule_pipeline | by_predecessor_pipeline |
|------|-----------------|------------------------|
| 同步处理 | PipeManager 直接查 flag 时间字典 | 全部转化为前驱关系 |
| set/wait flag 精度 | flag key 匹配有 bug，部分场景漏算 | 精确：WAIT 必须晚于对应 SET |
| 跨核同步 | 不支持 | 迭代收敛支持 |
| 张量依赖 | 无 | RAW/WAR/WAW 全支持 |
| 可调度顺序 | 严格按 op 序 | DAG，任意拓扑排序均可 |
| 总 latency | 偏低（漏掉 AIC 等 AIV 的依赖） | 正确 |
| 组件时间 | 正确 | 与 by_rule 完全一致 |

---

## 三、完整示例：FFN AIC-AIV 三阶段流水线

```
Stage 1 (AIC)       Stage 2 (AIV)       Stage 3 (AIC)
─────────────       ─────────────       ─────────────
copy GM→L1
copy L1→L0A/L0B
mmad
fixpipe
set_flag ──────────► wait_flag
                     copy GM→UB
                     relu
                     copy UB→GM
                     set_flag ──────────► wait_flag
                                          copy GM→L1
                                          ...
                                          mmad
                                          fixpipe
```

前驱关系：
- `set_flag(ffn_relu_i)` 的前驱 = fixpipe pipe 的最后 op
- `wait_flag(ffn_relu_i)` 的前驱 = `set_flag(ffn_relu_i)` + AIV_MTE2 pipe 前驱
- `relu` 的前驱 = AIV_MTE2 pipe 前驱（wait_flag 已更新 AIV_MTE2 pipe）
- `set_flag(ffn_mm2_i)` 的前驱 = AIV_MTE3 pipe 的最后 op（copy UB→GM）
- `wait_flag(ffn_mm2_i)` 的前驱 = `set_flag(ffn_mm2_i)` + AIC_MTE2 pipe 前驱
- Stage 3 的第一个 copy 的前驱 = AIC_MTE2 pipe 前驱（wait_flag 已更新 AIC_MTE2 pipe）
