# Eval 重新设计方案

## 目录

1. [工程与 Eval 理解](#1-工程与-eval-理解)
2. [张量多生产者多消费者问题](#2-张量多生产者多消费者问题)
3. [同步机制理解与前序 Op 统一模型](#3-同步机制理解与前序-op-统一模型)
4. [张量区域覆盖的高效查找算法](#4-张量区域覆盖的高效查找算法)
5. [设计方案](#5-设计方案)

---

## 1. 工程与 Eval 理解

### 1.1 整体数据流

```
DSL (用户编写)
  │
  ▼
IR Builder → KernelIR
  │
  ▼
backend_entity_build() → BackendEntity
  │
  ▼
Optimizer → list[SubTaskEntity]  (Task 展开 + 分核)
  │
  ▼
Eval → OperatorResult
```

### 1.2 Eval 的职责边界

Eval 接收 optim 产出的 `list[SubTaskEntity]`，核心工作：

1. **展开**：将 SubTask 内的 For/If 展开为静态 `OpEntity` 序列
2. **排程**：确定每个 Op 的执行时间
3. **计时**：通过 tileop costmodel 获取每个 Op 的延迟
4. **汇总**：输出总延迟、组件利用率等

**Eval 不做的事**：不决定 SubTask 的分核策略，不决定 Op 的计算逻辑——这些分别由 optim 和 DSL 负责。

### 1.3 Eval 需要处理的核心问题

排程阶段需要回答一个问题：**每个 Op 最早能什么时间开始？**

这个问题的答案取决于三类约束：

| 约束来源 | 含义 |
|---------|------|
| 组件空闲 | Op 使用的 CoreUnit 上一个任务必须完成 |
| 张量就绪 | Op 的输入张量必须被生产完成 / 输出张量的内存区域必须安全 |
| 同步机制 | barrier、set/wait 等显式同步约束 |

---

## 2. 张量多生产者多消费者问题

### 2.1 问题描述

在 Task 展开为 SubTask 后，一个逻辑张量会被切分为多个物理切片（slice），由不同的 SubTask 分别生产和消费。这导致了多对多的依赖关系：

```
张量 T (shape [100])

生产侧 (Task1 展开):
  SubTask_0: op_A 产出 T[0:10]
  SubTask_1: op_B 产出 T[10:20]
  SubTask_2: op_C 产出 T[20:30]
  ...

消费侧 (Task2 展开):
  SubTask_10: op_D 消费 T[0:20]   ← 需要等 op_A AND op_B 都完成
  SubTask_11: op_E 消费 T[10:30]  ← 需要等 op_B AND op_C 都完成
```

### 2.2 两种依赖方向

#### RAW (Read After Write) — 消费者等生产者

消费者 Op 读取某张量区域时，必须等**所有**覆盖该区域的生产者 Op 完成。

```
op_D 消费 T[0:20]
  op_A 产出 T[0:10]  ──┐
  op_B 产出 T[10:20] ──┼── op_D.start >= max(op_A.end, op_B.end)
                        ┘
```

关键点：消费者依赖的是**所有**有重叠区域的生产者，而非某一个。即使消费区域只与某个生产者的区域部分重叠，也必须等待该生产者完成。

#### WAR (Write After Read) — 生产者等消费者

新的生产者 Op 要写入某张量区域时，必须等**所有**读取该区域的消费者 Op 完成（安全写入）。

```
场景：Buffer 复用，新的 Task 要覆盖写入同一块内存

op_D 消费 T[0:20]    ──┐
op_E 消费 T[10:30]   ──┼── op_F.start >= max(op_D.end, op_E.end)
                        ┘
op_F 产出 T'[0:25]  ← 必须等 op_D 和 op_E 都读完
```

关键点：即使新的写入区域只与某个消费者的读取区域部分重叠，也必须等待。

#### WAW (Write After Write) — 后写者等先写者

同一区域的多次写入必须有序。后来的生产者必须等先前的生产者完成。

### 2.3 区域重叠检测

依赖关系的核心是**张量区域是否有重叠**。`TensorEntity` 已提供了检测能力：

```python
# backend_entity.py
def overlaps_with(self, other: 'TensorEntity') -> bool:
    if self.raw_name != other.raw_name:
        return False
    for i in range(len(self.shape)):
        self_start = self.offset[i]
        self_end = self.offset[i] + self.shape[i]
        other_start = other.offset[i]
        other_end = other.offset[i] + other.shape[i]
        if self_end <= other_start or other_end <= self_start:
            return False
    return True
```

判断依据：两个张量切片属于同一 `raw_name`，且各维度区间存在交集。

### 2.4 问题形式化

给定所有 SubTask 展开后的 Op 集合，每个 Op 关联一组输入张量和输出张量（都是 `TensorEntity`，携带 `raw_name`、`offset`、`shape` 信息）。

对任意 Op `X`，其**前序 Op 集合** `pred(X)` 包含：

```
pred(X) =
  { P | P.output ∩ X.input ≠ ∅ }    // RAW: P 产出了 X 要读的区域
  ∪ { C | C.input ∩ X.output ≠ ∅ }   // WAR: C 正在读 X 要写的区域
  ∪ { W | W.output ∩ X.output ≠ ∅, W 在 X 之前 }  // WAW
```

其中 `∩` 表示张量区域重叠。

---

## 3. 同步机制理解与前序 Op 统一模型

### 3.1 核心设计思想

**所有同步机制，在底层都转化为 Op 之间的前序关系（predecessor）。**

这意味着：
- 评估器（Eval）本身**不需要理解**每种同步的语义
- Eval 只需要知道：**这个 Op 的前序 Op 有哪些**，然后计算 `start_time = max(pred.end_time)`
- 每种同步类型的语义由**前序关系构建器**负责翻译

```
┌──────────────────────────────────────────────────────────────┐
│                     前序 Op 统一模型                           │
│                                                               │
│  各种同步语义                    统一的前序关系                   │
│  ┌─────────────┐               ┌──────────────────────┐     │
│  │ 组件空闲     │───────────────│                      │     │
│  │ 张量 RAW    │───────────────│  Op → set[pred Op]   │     │
│  │ 张量 WAR    │───────────────│                      │     │
│  │ pipe_barrier│───────────────│  start = max(         │     │
│  │ set/wait    │───────────────│    p.end for p in pred│     │
│  │ 任务间依赖  │───────────────│  )                    │     │
│  └─────────────┘               └──────────────────────┘     │
│                                                               │
│  评估器只知道前序关系，不知道同步类型的语义                          │
└──────────────────────────────────────────────────────────────┘
```

### 3.2 五类前序关系的来源

| 前序关系类型 | 语义 | 谁是 pred |
|-------------|------|----------|
| **Pipe 空闲** | 同一 CoreUnit 上的 Op 串行执行 | 该 CoreUnit 上上一个 Op |
| **张量 RAW** | 消费者必须等所有生产者 | 所有 output 与当前 op input 有重叠的 op |
| **张量 WAR** | 新写入必须等所有旧消费者完成 | 所有 input 与当前 op output 有重叠的 op |
| **pipe_barrier** | barrier 点之后同 pipe 的 op 必须等 barrier 之前所有同 pipe 的 op | barrier 之前该 pipe 上最后一个 op |
| **set/wait** | wait 必须等 set 完成 | 对应的 set op |

> **互斥组件不在此表中**。互斥是资源竞争约束，不是依赖关系，由 PipeTracker 内部合并处理。详见 [5.2.3 PipeTracker](#523-pipetracker--组件前序追踪互斥组件在内部合并不暴露给-predecessor)。

### 3.3 为什么统一为前序 Op 是好的

1. **解耦**：Eval 的排程逻辑不关心"为什么等待"，只关心"等谁"
2. **可扩展**：新增同步类型只需要在构建前序关系时加一条规则，Eval 核心逻辑不变
3. **可测试**：可以单独验证前序关系构建的正确性，再验证排程的正确性
4. **统一实现**：不需要在 eval 主循环里 `if op_code == SET_FLAG: ... elif op_code == BARRIER: ...` 的散落分支

---

## 4. 张量区域覆盖的高效查找算法

### 4.1 问题的特殊性分析

在 NPU 算子建模场景下，张量切片关系有三个重要的特殊性：

#### 特性一：生产者切片互不重叠

SubTask 展开时，每个 SubTask 覆盖唯一的 index 范围，产出的张量切片是**对原张量的无重叠划分**：

```
Tensor T shape [100]
SubTask_0: i=0  → 产出 T[0:10],   offset=[0]
SubTask_1: i=1  → 产出 T[10:20],  offset=[10]
SubTask_2: i=2  → 产出 T[20:30],  offset=[20]
...

特性: 所有生产者切片无重叠，形成对原张量的完整划分
      offset 遵循等差数列: [0, step, 2*step, ...]
```

#### 特性二：消费关系主要是三种模式

| 模式 | 频率 | 说明 |
|------|------|------|
| **1:1 精确匹配** | 最常见 | 消费者读取的切片恰好等于某个生产者的切片 |
| **1:N 完整覆盖** | 常见 | 消费者读取的切片恰好是 N 个生产者切片的完整拼接 |
| **不规则覆盖** | 罕见 | 消费者读取区域与生产者切片只有部分重叠 |

```
1:1 精确匹配 (最常见):
  Producer_0 产出 T[0:10]   Consumer_A 消费 T[0:10]   → 精确匹配，offset 完全一致

1:N 完整覆盖 (常见):
  Producer_0 产出 T[0:10]   Consumer_B 消费 T[0:30]   → 完整覆盖 Producer_0,1,2
  Producer_1 产出 T[10:20]
  Producer_2 产出 T[20:30]

不规则覆盖 (罕见):
  Producer_0 产出 T[0:10]   Consumer_C 消费 T[5:25]   → 部分重叠
```

#### 特性三：offset 是整数对齐的

所有切片的 offset 和 shape 都是整数，来源于 `i * tile_size` 形式的计算。

### 4.2 分层查找策略

基于以上特性，采用**三层分级查找**：

```
┌─────────────────────────────────────────────────────┐
│  Layer 1: Hash 精确匹配 (O(1))                       │
│  key = (raw_name, tuple(offset))                     │
│  覆盖场景: 1:1 精确匹配                               │
│  命中率: ~90%+                                       │
│                                                      │
│  ┌───────────────────────────────────────────────┐  │
│  │  Layer 2: Sorted Interval 覆盖查找 (O(log n)) │  │
│  │  每维度维护排序区间，二分查找                     │  │
│  │  覆盖场景: 1:N 完整覆盖                         │  │
│  │  命中率: ~9%                                    │  │
│  └───────────────────────────────────────────────┘  │
│                                                      │
│  ┌───────────────────────────────────────────────┐  │
│  │  Layer 3: 全量几何检测 (O(k))                   │  │
│  │  k = Layer 2 返回的候选集，通常很小              │  │
│  │  覆盖场景: 不规则覆盖                           │  │
│  │  命中率: <1%                                    │  │
│  └───────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

### 4.3 Layer 1: Hash 精确匹配

最常见场景：消费者的输入张量 offset 恰好与某个生产者的输出张量 offset 完全一致。

```python
# 索引结构
# key = (raw_name, tuple(offset))  →  ScheduledOp
_exact_match_index: dict[tuple[str, tuple], ScheduledOp] = {}

def register_producer(tensor: TensorEntity, sop: ScheduledOp):
    key = _make_key(tensor)
    _exact_match_index[key] = sop

def find_by_exact_match(tensor: TensorEntity) -> ScheduledOp | None:
    key = _make_key(tensor)
    return _exact_match_index.get(key)

def _make_key(tensor: TensorEntity) -> tuple[str, tuple]:
    name = tensor.raw_name or tensor.name
    return (name, tuple(tensor.offset))
```

**为什么 offset 精确匹配覆盖大多数场景？**

因为 SubTask 展开后，Task1 的 `i=0` SubTask 产出 `T[i*tm:(i+1)*tm]` = `T[0:tm]`，Task2 的 `i=0` SubTask 消费 `T[i*tm:(i+1)*tm]` = `T[0:tm]`。两者的 offset 完全一致。

### 4.4 Layer 2: Sorted Interval 覆盖查找

当消费者读取的切片跨越多个生产者切片时（1:N 覆盖），使用排序区间二分查找。

**核心数据结构：每维度排序区间列表**

```python
# 对每个 raw_name，每个维度维护一个排序的区间列表
# intervals[dim] = sorted list of (start, end, sop)

class DimIntervalIndex:
    """单维度的排序区间索引"""

    def __init__(self):
        # 按 start 排序的区间列表
        self._intervals: list[tuple[int, int, ScheduledOp]] = []

    def insert(self, start: int, end: int, sop: ScheduledOp):
        """插入区间（生产者切片）。由于生产者切片互不重叠，可以简单追加后排序。"""
        self._intervals.append((start, end, sop))
        # 批量注册后一次性排序，避免每次插入都排序
        self._sorted = False

    def finalize(self):
        """所有区间注册完毕后调用，执行排序"""
        self._intervals.sort(key=lambda x: x[0])
        self._sorted = True

    def query(self, q_start: int, q_end: int) -> list[ScheduledOp]:
        """
        查找所有与 [q_start, q_end) 有重叠的区间。
        利用生产者区间互不重叠的特性优化。

        由于区间互不重叠且已排序，二分查找起始位置后顺序扫描即可。
        """
        if not self._sorted:
            self.finalize()

        result = []
        # 二分查找：找到第一个 end > q_start 的区间
        # 等价于找到最后一个 start < q_end 的区间
        lo, hi = 0, len(self._intervals)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._intervals[mid][1] <= q_start:
                lo = mid + 1  # 该区间完全在查询左侧
            else:
                hi = mid

        # 从 lo 开始顺序扫描，直到 start >= q_end
        for i in range(lo, len(self._intervals)):
            s, e, sop = self._intervals[i]
            if s >= q_end:
                break  # 后续区间都在查询右侧
            result.append(sop)

        return result
```

**多维度组合查找**：

```python
class TensorRegionRegistry:
    """张量区域追踪，支持三层分级查找"""

    def __init__(self):
        # Layer 1: 精确匹配
        self._exact_producers: dict[tuple, ScheduledOp] = {}
        self._exact_consumers: dict[tuple, ScheduledOp] = {}

        # Layer 2: 区间索引
        # (raw_name, dim_index) → DimIntervalIndex
        self._interval_producers: dict[tuple, DimIntervalIndex] = {}
        self._interval_consumers: dict[tuple, DimIntervalIndex] = {}

    def register_producer(self, tensor: TensorEntity, sop: ScheduledOp):
        key = self._make_key(tensor)
        self._exact_producers[key] = sop
        # 同时注册到区间索引
        name = tensor.raw_name or tensor.name
        for d in range(len(tensor.shape)):
            idx_key = (name, d)
            if idx_key not in self._interval_producers:
                self._interval_producers[idx_key] = DimIntervalIndex()
            start = tensor.offset[d]
            end = start + tensor.shape[d]
            self._interval_producers[idx_key].insert(start, end, sop)

    def find_producers(self, tensor: TensorEntity) -> list[ScheduledOp]:
        """查找所有产出与 tensor 区域有重叠的 Op"""

        # Layer 1: 精确匹配
        key = self._make_key(tensor)
        exact = self._exact_producers.get(key)
        if exact is not None:
            return [exact]

        # Layer 2: 区间覆盖查找
        name = tensor.raw_name or tensor.name
        ndim = len(tensor.shape)

        if ndim == 0:
            return []

        # 逐维度查找，取交集
        dim_results = []
        for d in range(ndim):
            idx_key = (name, d)
            idx = self._interval_producers.get(idx_key)
            if idx is None:
                return []
            q_start = tensor.offset[d]
            q_end = q_start + tensor.shape[d]
            dim_results.append(set(idx.query(q_start, q_end)))

        # 多维交集
        if not dim_results:
            return []
        result = dim_results[0]
        for s in dim_results[1:]:
            result &= s

        return list(result)
```

### 4.5 复杂度分析

| 操作 | 暴力扫描 | 分层查找 | 说明 |
|------|---------|---------|------|
| 精确匹配注册 | O(1) | O(1) | Hash 插入 |
| 精确匹配查找 | O(n) | **O(1)** | Hash 查找，覆盖 ~90% |
| 区间覆盖查找 | O(n) | **O(d * log n)** | d 维度 × 二分查找 |
| 多维度组合 | O(n * d) | **O(d * (log n + k))** | k = 单维度匹配数 |
| 总体 (n 个 Op) | **O(n²)** | **~O(n)** | 因为大多数走 O(1) 精确匹配 |

### 4.6 进一步优化：利用生产者切片的规则性

由于生产者切片 offset 遵循等差数列 `[0, step, 2*step, ...]`，可以直接用除法计算覆盖了哪些生产者，避免二分查找：

```python
class RegularGridIndex:
    """
    利用等间距切片特性的 O(1) 查找。

    当所有生产者在某维度的 offset 间隔一致时，
    可以直接计算覆盖了哪些生产者，无需二分查找。
    """

    def __init__(self):
        # raw_name → {dim → (step, sorted_offsets)}
        self._grid_info: dict[str, dict[int, tuple[int, list[int]]]] = {}

    def register(self, tensor: TensorEntity, sop: ScheduledOp):
        """注册并检测是否形成规则网格"""
        name = tensor.raw_name or tensor.name
        # 收集 offset 并检测步长一致性
        ...

    def query(self, tensor: TensorEntity) -> list[ScheduledOp] | None:
        """
        如果是规则网格，O(1) 计算；否则返回 None 退回二分查找。
        """
        name = tensor.raw_name or tensor.name
        grid_info = self._grid_info.get(name)
        if grid_info is None:
            return None

        # 对每个维度:
        # covered_indices = range(q_start // step, ceil(q_end / step))
        # O(1) 计算覆盖的生产者索引范围
        ...
```

这是可选优化——实际场景中 Layer 1 + Layer 2 已经足够高效。当性能 profiling 发现瓶颈时再引入。

---

## 5. 设计方案

### 5.1 两阶段架构

```
┌─────────────────────────────────────┐
│  Phase 1: Build Predecessors        │
│  (构建前序关系图)                     │
│                                     │
│  输入: list[SubTaskEntity]          │
│  输出: 每个Op知道自己的pred列表       │
│                                     │
│  - 展开 SubTask → Op 序列           │
│  - 注册每个Op的input/output张量      │
│  - 构建Pipe前序、张量前序、同步前序   │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Phase 2: Schedule & Evaluate       │
│  (排程与计时)                        │
│                                     │
│  对每个Op (按SubTask顺序遍历):       │
│    start = max(p.end for p in pred) │
│    duration = costmodel(op)         │
│    end = start + duration           │
└─────────────────────────────────────┘
```

**关键点**：Phase 2 的逻辑极其简单——它只是一个通用的 DAG 排程器，完全不感知任何同步语义。

### 5.2 核心数据结构

#### 5.2.1 ScheduledOp — 包装 Op 及其调度信息

```python
@dataclass
class ScheduledOp:
    """包装一个 OpEntity，附加调度信息"""

    # 原始 Op
    op: OpEntity

    # 所属 SubTask
    sub_task: SubTaskEntity

    # ===== 由 Phase 1 构建 =====
    # 前序 Op 列表（统一的前序关系）
    predecessors: list['ScheduledOp'] = field(default_factory=list)

    # ===== 由 Phase 2 计算 =====
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
```

#### 5.2.2 TensorRegionRegistry — 张量区域追踪（三层分级查找）

详细算法设计见 [第 4 节](#4-张量区域覆盖的高效查找算法)。此处给出接口概览：

```python
class TensorRegionRegistry:
    """
    追踪所有 Op 对张量区域的读写关系，支持三层分级查找。

    Layer 1: Hash 精确匹配 — O(1)，覆盖 ~90% 场景
    Layer 2: Sorted Interval 二分查找 — O(d*log n)，覆盖 1:N 完整覆盖
    Layer 3: 几何重叠检测 — 兜底，极少触发
    """

    def register_producer(self, tensor: TensorEntity, sop: ScheduledOp): ...
    def register_consumer(self, tensor: TensorEntity, sop: ScheduledOp): ...
    def find_producers(self, tensor: TensorEntity) -> list[ScheduledOp]: ...
    def find_consumers(self, tensor: TensorEntity) -> list[ScheduledOp]: ...
```

#### 5.2.3 PipeTracker — 组件前序追踪（互斥组件在内部合并，不暴露给 predecessor）

**核心设计决策：互斥组件不进入 predecessor 模型。**

互斥与同步有本质区别：
- **同步/依赖**：A 需要等 B 的结果 → 有方向性的前序关系
- **互斥**：A 和 B 共享带宽，不能同时工作 → 无方向性的资源竞争

因此互斥应该由 PipeTracker **内部消化**：将互斥组件视为同一个虚拟 pipe，返回互斥组中最晚完成的那一个 op 作为 pipe 前序。对 ScheduledOp 来说，它只知道"pipe 上上一个 op 是谁"，不感知互斥的存在。

```
不互斥 (独立 pipe):
  MTE2: [op1]──[op3]
  MTE3: ──[op2]──[op4]
  → op3.pipe_pred = [op1],  op4.pipe_pred = [op2]

互斥 (虚拟合并为同一 pipe):
  MTE2: [op1]────────[op4]
  MTE3: ──────[op2]──[op3]
  合并时间线: op1 → op2 → op3 → op4 (串行)
  → op2.pipe_pred = [op1]  (PipeTracker 内部取 MTE2/MTE3 中最晚的 = op1)
  → op3.pipe_pred = [op2]  (同上, 最晚 = op2)
  → op4.pipe_pred = [op3]  (同上, 最晚 = op3)
```

```python
class PipeTracker:
    """
    追踪每个 CoreUnit 上的最后一个 Op。

    Pipe 空闲约束转化为：新 Op 的前序 = 该 Pipe 上最后一个 Op。
    互斥组件在内部合并处理，不暴露给外部的 predecessor 列表。
    """

    def __init__(self, mutex_config: MutexComponents):
        # CoreUnitPipeKey → ScheduledOp
        self._last_op: dict[CoreUnitPipeKey, ScheduledOp] = {}
        self._mutex_config = mutex_config

    def get_predecessors(self, units: list[CoreUnit],
                         core_idx: int) -> list[ScheduledOp]:
        """
        获取组件上的前序 Op。

        对互斥组件：返回互斥组中 end_time 最大的那个 op（视为同一 pipe）。
        对非互斥组件：返回该 pipe 上最后一个 op。
        返回结果中每个 pipe 至多一个 predecessor，语义清晰。
        """
        preds = []
        for unit in units:
            pred = self._get_last_op_in_mutex_group(unit, core_idx)
            if pred is not None:
                preds.append(pred)
        return preds

    def _get_last_op_in_mutex_group(self, unit: CoreUnit,
                                     core_idx: int) -> ScheduledOp | None:
        """
        获取互斥组中最晚完成的 Op。
        将互斥组件视为同一个虚拟 pipe。

        例: MTE2 和 MTE3 互斥
          last_on_MTE2 = op1 (end=10)
          last_on_MTE3 = op2 (end=15)
          → 返回 op2 (互斥组中最晚)
        """
        key = CoreUnitPipeKey(unit, core_idx)
        best = self._last_op.get(key)
        best_time = best.end_time if best else -1

        for mutex_unit in self._mutex_config.get_mutex(unit):
            mutex_key = CoreUnitPipeKey(mutex_unit, core_idx)
            mutex_op = self._last_op.get(mutex_key)
            if mutex_op is not None and mutex_op.end_time > best_time:
                best = mutex_op
                best_time = mutex_op.end_time

        return best

    def update(self, units: list[CoreUnit | str],
               core_idx: int, sop: ScheduledOp):
        """更新组件上的最后一个 Op（互斥组件各自独立追踪，查询时合并）"""
        for unit in units:
            if isinstance(unit, CoreUnit):
                key = CoreUnitPipeKey(unit, core_idx)
                self._last_op[key] = sop
```

**为什么不直接在 update 时同步更新互斥组件？**

选择"各自独立追踪，查询时合并"而非"update 时同时写入互斥组件"，原因是：
- barrier 前序需要区分组件（barrier 只阻塞特定 pipe，不影响互斥 pipe 的 barrier 状态）
- 保持每个组件的时间线独立可查，调试时更清晰
- 合并逻辑只在查询时执行，频率低（每个 op 查一次），开销可忽略

#### 5.2.4 SyncTracker — 同步前序追踪

```python
class SyncTracker:
    """
    追踪 barrier 和 set/wait 的前序关系。

    所有同步语义都翻译为：wait/barrier 后的 Op 的前序 = 对应的同步 Op。
    """

    def __init__(self):
        # ===== pipe_barrier =====
        # CoreUnitPipeKey → 该 pipe 上 barrier 点的 ScheduledOp
        # 注意：使用 pop 语义——barrier 前序被消费后即清除，避免永久影响后续 Op
        self._barrier_points: dict[CoreUnitPipeKey, ScheduledOp] = {}

        # ===== 核内 set/wait =====
        # flag_id → SET_FLAG 对应的 ScheduledOp
        self._flag_set_ops: dict[str, ScheduledOp] = {}

        # ===== 跨核 sync_block =====
        # (flag_id, CoreUnitPipeKey) → SET_FLAG 对应的 ScheduledOp
        # key 包含 src_unit + core_idx，因为跨核需要区分不同核的 set
        self._block_set_ops: dict[tuple[str, CoreUnitPipeKey], ScheduledOp] = {}

    # ── Barrier ──

    def process_barrier(self, barrier_unit: CoreUnit,
                        core_idx: int, sop: ScheduledOp,
                        pipe_tracker: PipeTracker):
        """
        处理 pipe_barrier。

        barrier Op 的前序 = 该 pipe 上当前最后一个 Op（含互斥合并）
        记录 barrier 点，后续同 pipe 的第一个 Op 以此为前序（一次性消费）。
        """
        pipe_preds = pipe_tracker.get_predecessors([barrier_unit], core_idx)
        sop.predecessors.extend(pipe_preds)

        key = CoreUnitPipeKey(barrier_unit, core_idx)
        self._barrier_points[key] = sop

    def pop_barrier_predecessor(self, unit: CoreUnit,
                                core_idx: int) -> ScheduledOp | None:
        """
        获取并清除 barrier 前序。

        pop 语义保证 barrier 只影响其后的第一个 Op，
        之后的 Op 恢复正常的 pipe 流水线。
        """
        key = CoreUnitPipeKey(unit, core_idx)
        return self._barrier_points.pop(key, None)

    # ── SET_FLAG ──

    def process_set_flag(self, flag_id: str, src_unit: CoreUnit,
                         core_idx: int, sop: ScheduledOp):
        """处理 SET_FLAG：记录 set op"""
        if flag_id.startswith("block_"):
            # 跨核：按 (flag_id, src_unit@core_idx) 存储
            key = (flag_id, CoreUnitPipeKey(src_unit, core_idx))
            self._block_set_ops[key] = sop
        else:
            self._flag_set_ops[flag_id] = sop

    # ── WAIT_FLAG ──

    def get_wait_predecessor(self, flag_id: str, src_unit: CoreUnit,
                             core_idx: int,
                             current_sub_task: SubTaskEntity) -> ScheduledOp | None:
        """
        获取 WAIT_FLAG 的前序（对应的 SET_FLAG op）。

        核内：直接按 flag_id 查找。
        跨核：按 (flag_id, src_unit@对方核) 查找。
              需要迭代收敛处理循环依赖。
        """
        if flag_id.startswith("block_"):
            # 跨核查找：src_unit 来自 config，core_idx 需要找到对方核的
            # 实际匹配逻辑：遍历 _block_set_ops 中同 flag_id 的所有条目
            for (fid, pipe_key), sop in self._block_set_ops.items():
                if fid == flag_id and pipe_key.raw_key == src_unit:
                    return sop
            return None
        else:
            return self._flag_set_ops.get(flag_id)

    # ── 迭代收敛支持 ──

    def get_block_snapshot(self) -> dict:
        """获取跨核 flag 快照，用于收敛判断"""
        return {k: v.end_time for k, v in self._block_set_ops.items()}

    def is_converged(self, prev_snapshot: dict, tolerance: float = 1e-6) -> bool:
        """判断跨核 flag 是否收敛"""
        current = self.get_block_snapshot()
        if set(current.keys()) != set(prev_snapshot.keys()):
            return False
        return all(abs(current[k] - prev_snapshot[k]) < tolerance for k in current)

    def reset_for_iteration(self):
        """重置 pipe 相关状态，保留跨核 flag 信息"""
        self._barrier_points.clear()
        self._flag_set_ops.clear()
        # 注意：_block_set_ops 保留，因为跨核信息需要跨迭代保存
```

### 5.3 Phase 1: 构建前序关系

#### 5.3.1 辅助函数

```python
def _assign_ctx(sub_task: SubTaskEntity, eval_ctx: EvalCtxEntity) -> EvalCtxEntity:
    """为 SubTask 创建独立求值上下文，绑定 index 值"""
    ctx = eval_ctx.create_tmp_ctx()
    for k, v in sub_task.indices.items():
        ctx.assign(k, v)
    return ctx

def _get_core_units(op: OpEntity) -> list[CoreUnit]:
    """获取 Op 关联的计算组件"""
    if op.op_code == TileOpCode.COPY:
        src_mem = op.inputs[0].mem_loc
        dst_mem = op.outputs[0].mem_loc
        return op.op_code.get_core_units(src_mem, dst_mem)
    return op.op_code.get_core_units()
```

#### 5.3.2 构建前序主流程

```python
def build_predecessors(sub_task_list: list[SubTaskEntity],
                       eval_ctx: EvalCtxEntity,
                       mutex_config: MutexComponents) -> list[ScheduledOp]:
    """
    遍历所有 SubTask，展开 Op，构建完整的前序关系图。
    """
    tensor_registry = TensorRegionRegistry()
    pipe_tracker = PipeTracker(mutex_config)
    sync_tracker = SyncTracker()
    all_scheduled_ops = []

    # 记录每个 SubTask 的最后一个 ScheduledOp（用于 pre_sub_task 控制依赖）
    subtask_last_op: dict[int, ScheduledOp] = {}

    for sub_task in sub_task_list:
        ctx = _assign_ctx(sub_task, eval_ctx)
        op_list = sub_task.expand(ctx)
        first_sop_of_subtask = None

        for op in op_list:
            if op.level == OpLevel.HOST_OP:
                continue

            sop = ScheduledOp(op=op, sub_task=sub_task)
            all_scheduled_ops.append(sop)

            if first_sop_of_subtask is None:
                first_sop_of_subtask = sop

            # ===== 构建前序关系 =====
            predecessors = []

            if op.op_code == TileOpCode.SET_FLAG:
                flag_id = op.config["flag_id"]
                src_unit = op.config.get("src_unit")
                sync_tracker.process_set_flag(flag_id, src_unit, sub_task.core_idx, sop)
                # SET_FLAG 也需要注册 pipe_tracker（它占据组件时间线）
                if src_unit is not None:
                    pipe_tracker.update([src_unit], sub_task.core_idx, sop)

            elif op.op_code == TileOpCode.WAIT_FLAG:
                flag_id = op.config["flag_id"]
                src_unit = op.config.get("src_unit")
                dst_unit = op.config.get("dst_unit")
                core_idx = sub_task.core_idx

                # 1. 前序 = 对应的 set op
                set_pred = sync_tracker.get_wait_predecessor(
                    flag_id, src_unit, core_idx, sub_task)
                if set_pred is not None:
                    predecessors.append(set_pred)

                # 2. pipe 前序（wait 占据组件时间线）
                if dst_unit is not None:
                    pipe_preds = pipe_tracker.get_predecessors([dst_unit], core_idx)
                    predecessors.extend(pipe_preds)

                # 3. 更新 pipe_tracker：wait 阻塞后的时间
                #    wait 的 ScheduledOp 自身作为 pipe 上的最后一个 op
                if dst_unit is not None:
                    pipe_tracker.update([dst_unit], core_idx, sop)

                # 4. 跨核 block_all 场景：阻塞本核所有同类型组件
                if flag_id.startswith("block_") and dst_unit is None:
                    core_type = sub_task.root_task.core_type
                    all_units = [u for u in CoreUnit if u.core_type == core_type]
                    pipe_preds = pipe_tracker.get_predecessors(all_units, core_idx)
                    predecessors.extend(pipe_preds)
                    pipe_tracker.update(all_units, core_idx, sop)

            elif op.op_code == TileOpCode.BARRIER:
                barrier_unit = op.config.get("barrier_unit", CoreUnit.VEC)
                sync_tracker.process_barrier(
                    barrier_unit, sub_task.core_idx, sop, pipe_tracker)
                # barrier 也占据 pipe 时间线
                pipe_tracker.update([barrier_unit], sub_task.core_idx, sop)

            else:
                # --- 常规 Op: 收集所有来源的前序 ---
                core_units = _get_core_units(op)
                core_idx = sub_task.core_idx

                # 1. Pipe 空闲前序
                pipe_preds = pipe_tracker.get_predecessors(core_units, core_idx)
                predecessors.extend(pipe_preds)

                # 2. Barrier 前序（barrier_point 在被使用后自动失效，见 SyncTracker）
                for unit in core_units:
                    barrier_pred = sync_tracker.pop_barrier_predecessor(unit, core_idx)
                    if barrier_pred is not None:
                        predecessors.append(barrier_pred)

                # 3. 张量 RAW 前序（消费者等生产者）
                for input_tensor in op.inputs:
                    if isinstance(input_tensor, TensorEntity) and input_tensor.offset is not None:
                        producers = tensor_registry.find_producers(input_tensor)
                        predecessors.extend(producers)

                # 4. 张量 WAR 前序（生产者等消费者）
                for output_tensor in op.outputs:
                    if isinstance(output_tensor, TensorEntity) and output_tensor.offset is not None:
                        consumers = tensor_registry.find_consumers(output_tensor)
                        predecessors.extend(consumers)

                # 5. 张量 WAW 前序（后写者等先写者——先查再注册）
                for output_tensor in op.outputs:
                    if isinstance(output_tensor, TensorEntity) and output_tensor.offset is not None:
                        prev_producers = tensor_registry.find_producers(output_tensor)
                        predecessors.extend(prev_producers)

                # --- 注册当前 Op 的张量读写 ---
                for output_tensor in op.outputs:
                    if isinstance(output_tensor, TensorEntity) and output_tensor.offset is not None:
                        tensor_registry.register_producer(output_tensor, sop)

                for input_tensor in op.inputs:
                    if isinstance(input_tensor, TensorEntity) and input_tensor.offset is not None:
                        tensor_registry.register_consumer(input_tensor, sop)

                # --- 更新 Pipe Tracker ---
                pipe_tracker.update(core_units, core_idx, sop)

            # 去重
            sop.predecessors = list(set(predecessors))

        # 显式处理 pre_sub_task 控制依赖
        if first_sop_of_subtask is not None and sub_task.pre_sub_task is not None:
            for pre_task in sub_task.pre_sub_task:
                last_op = subtask_last_op.get(id(pre_task))
                if last_op is not None:
                    first_sop_of_subtask.predecessors.append(last_op)

        # 记录当前 SubTask 的最后一个 ScheduledOp
        if all_scheduled_ops:
            subtask_last_op[id(sub_task)] = all_scheduled_ops[-1]

    return all_scheduled_ops
```

**注意点**：
- SET_FLAG / BARRIER / WAIT_FLAG 都需要注册到 pipe_tracker，因为它们占据组件的时间线
- WAW 处理：先 `find_producers(output)` 再 `register_producer(output)`，确保后写者等待先写者
- 张量注册时检查 `offset is not None`：非切片张量（无 raw_name / offset）不参与区域覆盖查找
- Barrier 使用 `pop_barrier_predecessor`（一次性消费，用后清除）而非 `get`，见下方 SyncTracker 修订

### 5.4 Phase 2: 排程与计时

```python
def schedule_and_evaluate(all_scheduled_ops: list[ScheduledOp],
                          arc_config, l2_cache) -> OperatorResult:
    """
    DAG 排程 + 计时 + 结果汇总。
    """
    max_latency = 0.0
    max_latency_core = 0
    component_working: dict[CoreUnitPipeKey, float] = {}  # 组件实际工作时间
    component_start: dict[CoreUnitPipeKey, float] = {}     # 组件首次开始时间
    component_end: dict[CoreUnitPipeKey, float] = {}       # 组件最终完成时间
    trace = []
    data_transfer = {}
    small_pkt_transfer = {}

    for sop in all_scheduled_ops:
        op = sop.op

        # 跳过同步类 Op（它们的前序已约束了后续 Op 的时间，
        # 自身 duration=0，但仍需确定 start/end 用于被后续 Op 引用）
        if op.op_code in (TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG,
                          TileOpCode.BARRIER):
            pred_end = max((p.end_time for p in sop.predecessors), default=0.0)
            sop.start_time = pred_end
            sop.end_time = pred_end  # 同步 Op duration = 0
            sop.duration = 0.0
            continue

        # 1. 前序 Op 的最大完成时间
        pred_end_time = max(
            (p.end_time for p in sop.predecessors), default=0.0
        )

        # 2. 将 OpEntity 转换为 TileOpEntity 并计算耗时
        core_units = _get_core_units(op)
        tile_op = _to_tile_op(op, core_units, arc_config, l2_cache)
        latency = tile_op_dispatch(tile_op=tile_op, op_type=TileOpType.PLAIN)

        # 3. 确定时间
        sop.start_time = pred_end_time
        sop.duration = latency.latency
        sop.end_time = pred_end_time + latency.latency
        sop.core_units = core_units

        # 4. 汇总统计数据
        core_idx = sop.sub_task.core_idx
        for unit in core_units:
            key = CoreUnitPipeKey(unit, core_idx)
            component_working[key] = component_working.get(key, 0) + latency.latency
            if key not in component_start:
                component_start[key] = sop.start_time
            component_end[key] = sop.end_time

        if sop.end_time > max_latency:
            max_latency = sop.end_time
            max_latency_core = core_idx

        # L2 / 数据搬运统计
        if op.op_code == TileOpCode.COPY:
            ...

        # 5. 生成 Trace
        _add_trace(trace, op, sop.start_time, sop.duration, core_units, core_idx)

    # 构建 OperatorResult
    result = OperatorResult()
    result.latency = max_latency
    result.aic_cube_time = component_working.get(CoreUnitPipeKey(CoreUnit.CUBE, max_latency_core), 0)
    result.aic_mte2_time = component_working.get(CoreUnitPipeKey(CoreUnit.AIC_MTE2, max_latency_core), 0)
    # ... 其他组件
    result.trace = {"traceEvents": trace}
    return result
```

#### 5.4.1 TileOp 转换函数

```python
def _to_tile_op(op: OpEntity, core_units: list[CoreUnit],
                arc_config, l2_cache) -> TileOpEntity:
    """将 OpEntity 转换为 TileOp Costmodel 的入口参数"""
    inputs = [TileEntity.from_op_entity(inp) for inp in op.inputs]
    outputs = [TileEntity.from_op_entity(out) for out in op.outputs]

    # L2 cache 模拟（仅对 COPY 操作）
    if op.op_code == TileOpCode.COPY:
        ...  # 同现有 _l2_access 逻辑

    context = TileOpContext(
        arc_config=arc_config,
        core_num=...,  # 根据 core_type 取 aic_core_num 或 aiv_core_num
        barrier=False,  # barrier context 暂不透传，后续方案再讨论
        enable_small_pkt_bw=True
    )

    return TileOpEntity(
        magic=uuid.uuid4().int,
        i_operand=inputs,
        o_operand=outputs,
        context=context,
        opcode=op.op_code
    )
```

#### 5.4.2 ScheduledOp 补充字段

```python
@dataclass
class ScheduledOp:
    op: OpEntity
    sub_task: SubTaskEntity
    predecessors: list['ScheduledOp'] = field(default_factory=list)

    # Phase 2 计算
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    core_units: list[CoreUnit] = field(default_factory=list)  # Phase 2 填充，用于汇总和 trace
```

### 5.5 各同步类型到前序 Op 的映射详解

#### 5.5.1 Pipe 空闲 → Pipe 前序

```
时间线:
VEC: [sop_1]──[sop_2]──[sop_3]

构建前序:
  sop_2.predecessors += [sop_1]    (VEC 上上一个)
  sop_3.predecessors += [sop_2]    (VEC 上上一个)

互斥组件 (PipeTracker 内部处理，不进入 predecessors):
  AIV_MTE2 和 AIV_MTE3 互斥
  sop (on MTE2).pipe_pred = PipeTracker 取 MTE2/MTE3 中 end_time 最大的那个 op
  → 返回单个 predecessor，ScheduledOp 不感知互斥
```

#### 5.5.2 张量 RAW → 多生产者前序

```
op_A 产出 T[0:10]   → tensor_registry.register_producer(T[0:10], sop_A)
op_B 产出 T[10:20]  → tensor_registry.register_producer(T[10:20], sop_B)
op_C 产出 T[20:30]  → tensor_registry.register_producer(T[20:30], sop_C)

op_D 消费 T[0:20]:
  producers = tensor_registry.find_producers(T[0:20])
  → T[0:10] overlaps T[0:20]? Yes → sop_A
  → T[10:20] overlaps T[0:20]? Yes → sop_B
  → T[20:30] overlaps T[0:20]? No
  sop_D.predecessors += [sop_A, sop_B]

排程结果:
  sop_D.start_time = max(sop_A.end_time, sop_B.end_time)
```

#### 5.5.3 张量 WAR → 多消费者前序

```
op_D 消费 T[0:20]   → tensor_registry.register_consumer(T[0:20], sop_D)
op_E 消费 T[10:30]  → tensor_registry.register_consumer(T[10:30], sop_E)

op_F 产出 T'[0:25] (同一 raw_name):
  consumers = tensor_registry.find_consumers(T'[0:25])
  → T[0:20] overlaps T'[0:25]? Yes → sop_D
  → T[10:30] overlaps T'[0:25]? Yes → sop_E
  sop_F.predecessors += [sop_D, sop_E]

排程结果:
  sop_F.start_time = max(sop_D.end_time, sop_E.end_time)
```

#### 5.5.4 pipe_barrier → barrier 前序

```
VEC 时间线: [sop_1][sop_2][sop_3] ──barrier── [sop_4][sop_5]

构建前序:
  barrier_sop.predecessors += [sop_3]   (VEC 上当前最后一个)
  记录 barrier_point[VEC@core] = barrier_sop

  sop_4.predecessors += [barrier_sop]   (barrier 后的 Op 以 barrier 为前序)
  sop_4.predecessors += [sop_3]         (Pipe 空闲前序)

  → sop_4.start = max(barrier_sop.end, sop_3.end)
  → 由于 barrier_sop 在 sop_3 之后，barrier_sop.end >= sop_3.end
  → 所以 sop_4.start = barrier_sop.end，效果就是等 VEC 完全空闲
```

#### 5.5.5 set/wait → flag 前序

```
核A: sop_set  (SET_FLAG, flag_id="f1")
核B: sop_wait (WAIT_FLAG, flag_id="f1")

构建前序:
  sync_tracker.process_set_flag("f1", sop_set)
  → 记录 _flag_set_ops["f1"] = sop_set

  sop_wait 前序构建:
  set_pred = sync_tracker.get_wait_predecessor("f1")
  → sop_set
  sop_wait.predecessors += [sop_set]

排程结果:
  sop_wait.start >= sop_set.end
```

### 5.6 eval() 完整主流程（含迭代收敛）

```python
class EvalRulePipeImpl(EngEvaluation):

    def eval(self, sub_task_list: list[SubTaskEntity]) -> OperatorResult:
        # 初始化
        for sub_task in sub_task_list:
            sub_task.task_end_time = 0.0

        prev_snapshot = {}
        loop_count = 0
        max_loops = 10

        while True:
            # Phase 1: 构建前序关系
            all_sops = build_predecessors(
                sub_task_list, self.eval_ctx, self.mutex_config)

            # Phase 2: 排程与计时
            result = schedule_and_evaluate(
                all_sops, self.arc_config, self.l2_cache)

            # 收敛检查
            current_snapshot = {}
            for sop in all_sops:
                if sop.op.op_code == TileOpCode.SET_FLAG:
                    flag_id = sop.op.config["flag_id"]
                    if flag_id.startswith("block_"):
                        src_unit = sop.op.config.get("src_unit")
                        key = (flag_id, CoreUnitPipeKey(src_unit, sop.sub_task.core_idx))
                        current_snapshot[key] = sop.end_time

            if self._is_converged(current_snapshot, prev_snapshot):
                break
            if loop_count >= max_loops:
                logger.warning("跨核同步未收敛")
                break

            prev_snapshot = current_snapshot
            # 重置状态，保留跨核 flag
            for sub_task in sub_task_list:
                sub_task.task_end_time = 0.0
            loop_count += 1

        # 后处理
        result.aic_cycles = round(result.aic_cube_time * self.arc_config.clock_freq)
        result.aiv_cycles = round(result.aiv_vec_time * self.arc_config.clock_freq)
        return result

    def _is_converged(self, current, prev, tolerance=1e-6) -> bool:
        if set(current.keys()) != set(prev.keys()):
            return False
        return all(abs(current[k] - prev[k]) < tolerance for k in current)
```

**迭代逻辑说明**：

- 每轮迭代都完整重跑 Phase 1（构建前序）+ Phase 2（排程计时）
- 跨核 flag 的 end_time 在 Phase 2 中确定，下一轮 Phase 1 时作为 WAIT_FLAG 的前序
- 收敛条件：所有跨核 flag 的 end_time 变化 < 1e-6 微秒
- 最多 10 轮，超出则警告并使用当前结果

### 5.7 pre_sub_task 的处理

`SubTaskEntity.pre_sub_task` 记录了 Task 级别的前序依赖。在统一前序模型下：

**如果前序依赖可以通过张量 RAW/WAR 自然表达**（前序 Task 的输出与当前 Task 的输入有重叠），则 `pre_sub_task` 不需要额外处理，张量前序已经覆盖。

**如果前序依赖是纯控制依赖**（没有张量层面的数据流），则需要显式将前序 SubTask 的最后一个 Op 加入当前 SubTask 第一个 Op 的前序列表。

```python
# 显式处理控制依赖
if sub_task.pre_sub_task is not None:
    for pre_task in sub_task.pre_sub_task:
        last_op_of_pre = get_last_op_of_subtask(pre_task)
        if last_op_of_pre is not None:
            first_op_of_current.predecessors.append(last_op_of_pre)
```

### 5.8 文件结构

```
core/backend/engineering_costmodel/evaluation/
├── eng_evaluation.py                  # 抽象基类 (不变)
├── eng_evaluation_dispatch.py         # 分发函数 (不变)
└── by_rule_pipeline/
    ├── eval_by_rule_pipe.py           # Eval 主类 (重写): eval() + schedule_and_evaluate()
    ├── build_predecessors.py          # Phase 1 前序构建 (新增)
    ├── scheduled_op.py                # ScheduledOp 定义 (新增)
    ├── tensor_region_registry.py      # 张量区域追踪 (新增): 含 DimIntervalIndex
    ├── pipe_tracker.py                # 组件前序追踪 (新增)
    └── sync_tracker.py                # 同步前序追踪 (新增)
```

**原 `pipe_manager.py` 被上述文件替代，不再保留。**

### 5.9 接口设计

外部接口不变：

```python
class EvalRulePipeImpl(EngEvaluation):
    def __init__(self, backend_config: BackendConfig, eval_ctx: EvalCtxEntity): ...
    def eval(self, sub_task_list: list[SubTaskEntity]) -> OperatorResult: ...
```

### 5.10 设计要点总结

| 设计决策 | 原因 |
|---------|------|
| 所有同步统一为前序 Op | 解耦同步语义与排程逻辑；Eval 核心只做 `max(pred.end)` |
| 互斥组件不进入 predecessor 模型 | 互斥是资源竞争，不是依赖关系；由 PipeTracker 内部合并为虚拟 pipe |
| 多生产者多消费者通过区域重叠检测 | 正确反映 NPU 实际的切片级依赖关系 |
| 三层分级查找（Hash → Interval → Geometric） | ~90% 走 O(1) 精确匹配，整体接近 O(n) |
| 两阶段架构（构建前序 + 排程计时） | 职责分离，前序构建可独立测试 |
| `pre_sub_task` 作为控制依赖的兜底 | 保证即使没有张量数据流，控制依赖也能正确表达 |
