# CV Pipe 建模说明

本文档固化工程可达模型中的 CV 通信规则，适用于 `1 AIC + 2 AIV` 核组结构下的 AIC/AIV 生产消费流水。

## 为什么不用裸 workspace copy

旧写法常见模式是：

```python
T.copy(aic_result, workspace[...])
T.copy(workspace[...], aiv_local)
```

裸 copy 描述了 GM 地址和搬运，但跨 task 的调度还需要以下信息：

- producer/consumer token。
- channel 容量与背压。
- fanout，例如 AIC 生产一次、AIV0/AIV1 各消费一次。

因此跨 CV task 的中间结果必须使用 `QueuePipe` 或 `BroadcastPipe`。

## Pipe 选择

| 场景 | 推荐 API | 说明 |
| --- | --- | --- |
| 一个 producer，一个 consumer | `T.QueuePipe` | 用 token 匹配读者，数据用完后释放 |
| 一个 producer，多个 consumer | `T.BroadcastPipe(fanout=n)` | 各读者独立 pop，最后一个读者用完数据后释放整槽 |
| 多个 producer 汇成一个 token | `T.QueuePipe(producers=n)` | consumer 等待 producer 数满足后才可运行 |
| 仅同步，不产生搬运事件 | `T.QueuePipe` / `T.BroadcastPipe` | 用于 UB/L1 常驻状态或纯 token |
| 多个 producer，多个 consumer | `T.BroadcastPipe(producers=m, fanout=n)` | 全部生产者完成后读者可运行 |
| 需要建模 workspace 搬运 | 在数据 pipe 上使用 `pipe[...]` | `T.copy` 生成实际读写事件，`push/pop` 表达同步 |

## 标准模式

`QueuePipe` 和 `BroadcastPipe` 的 `push/pop` 都写在 task 的 `for` 循环外。需要按条件交接时，将条件分支也放在循环外。如果原生循环的每次迭代都独立交接一个 token，将迭代维度放进 `T.task` 的 `grid`，让每次交接有对应的 task 实例。

```python
pipe = T.BroadcastPipe("workspace_s", shape=(BM, BN), dtype="float32",
                       capacity=2, fanout=2, bind="same_cv_group")

with T.task("qk", grid=(tiles,), core_type="AIC") as i:
    s_l0c = T.alloc.l0c((BM, BN), "float32")
    ...
    T.copy(s_l0c[0:BM, 0:BN], pipe[0:BM, 0:BN])
    pipe.push(token=i)
```

两个读者各读一半。下面假设 `BM` 为偶数，`lane` 同时用于读者编号和起始行。

```python
with T.task("softmax", grid=(tiles, 2), core_type="AIV") as (i, lane):
    pipe.pop(token=i, consumer=lane)
    s_ub = T.alloc.ub((BM // 2, BN), "float32")
    T.copy(pipe[lane * (BM // 2):(lane + 1) * (BM // 2), 0:BN], s_ub)
```

若两个读者各自需要完整的一块，使用相同的切片，保留两个不同的读者编号。

```python
with T.task("read_full_tile", grid=(tiles, 2), core_type="AIV") as (i, lane):
    pipe.pop(token=i, consumer=lane)
    s_ub = T.alloc.ub((BM, BN), "float32")
    T.copy(pipe[0:BM, 0:BN], s_ub)
```

以上两种读法都等最后一个读者用完后才回收整槽。

## Fanout 与 producers

AIC push 一次、AIV0/AIV1 各 pop 一次：

```python
pipe = T.BroadcastPipe(capacity=2, fanout=2, bind="same_cv_group")
pipe.push(token=token)
pipe.pop(token=token, consumer=0)
pipe.pop(token=token, consumer=1)
```

若尾块只有一个读者，生产者在同一条 pipe 上指定本次读者数。该读者消费后即可释放尾块的槽。

```python
pipe.push(token=tail, fanout=1)
pipe.pop(token=tail, consumer=0)
```

两个生产者也可以共同发布给一个读者。下例各条调用分别位于对应的生产或消费 task 中。

```python
pipe = T.BroadcastPipe(capacity=1, producers=2, fanout=2)
pipe.push(token=i, fanout=1)  # 生产者 A
pipe.push(token=i, fanout=1)  # 生产者 B
pipe.pop(token=i, consumer=0)  # 等两个生产者都已发布
```

若 B 省略 `fanout`，它将继承声明值 2，与 A 的 1 不一致，该 token 的发布会报错。

第一版只表达同步和搬运时间，不隐含 reduce/accumulate 语义。如果多个 producer 写同一 pipe workspace，算子 DSL 必须通过 copy slice 明确说明这是覆盖、拼接还是后续归约。

## KVQuant 的 L1 三缓冲

KVQuant 每个 AIC 为 KV 分配三个 L1 槽。一个槽容纳 128 行、每行 512 个 bf16，占 `128 × 512 × 2 = 131072` 字节，即 128 KiB。这里一个 CV 组对应一个 AIC，`bind="same_cv_group"`、`capacity=3` 表示每个 AIC 占用 384 KiB。BMM1 和 BMM2 读取同一份 KV，所以 `fanout=2`，一个槽仍只存一份 KV。若有两个 AIC，各自保留本地三缓冲，L1 共占 768 KiB。

下例用一维视图表示单槽的 NZ 存储。LoadQK 按 D 维分两半写入，尾块的有效行数按 16 对齐。例如尾块有 33 行时，每半实际搬运 `48 × 256` 个 bf16。槽号随本核的 tile 序号循环，尾块沿用相同的槽尺寸。

```python
kv_l1_pipe = T.BroadcastPipe("kvqsa_l1_kv", shape=(S2_BASE * D_KV,),
                             dtype="bfloat16", mem_loc="L1", capacity=3,
                             fanout=2, bind="same_cv_group", fixed_slots=True)

# Split-G 的 LoadQK 从 GM 广播 pipe 读取 NZ 块并写入 L1，偏移以 bf16 元素为单位。
kv_workspace.pop(token=q * TOTAL_TILES + kb, consumer=gp)
aligned_rows = T.ceildiv(k_count, 16) * 16
half_elems = aligned_rows * (D_KV // 2)
for half in T.serial(2):
    d_block = half * (D_KV // 32)
    T.compute.data_copy(
        kv_workspace[d_block:d_block + D_KV // 32, 0:aligned_rows, 0:16],
        dst=kv_l1_pipe[half * half_elems:(half + 1) * half_elems],
        overload="params", count=half_elems,
        gm_strides=(aligned_rows * 16, 16, 1),
    )
kv_l1_pipe.push(token=token, slot=tile_ordinal % 3)
```

BMM1 和 BMM2 分别用 `consumer=0` 和 `consumer=1` 读取同一 L1 槽。tile 0 和 tile 3 都申请槽 0，下一次写这个槽须等前一份 KV 的两个 BMM 都读完。LoadQK 在同一 task 内读 GM 源槽、写 L1 目标槽，已有交接会把同槽 GM 发布顺序传到 L1。

A5 的 KVQuant 和 SparseFlashAttention 在每组 workspace 最多处理一个 query 时，按 token 升序发布 GM 中的 KV tile，对应原生 S2 循环。同组承接多个 query 时，DSL 按 query 轮询放置任务，保留默认准入顺序。

## FlashAttention 的同槽分阶段发布

arch22 的 BMM1 将 FP32 QK 写入 GM，Vec1 分行块读 QK，将 cast 后的 FP16/BF16 P 写回同一槽，BMM2 再将 P 读入 L1。三个任务共享一个固定槽 Queue。以下节选用 `T.copy` 简写实际算子的 Fixpipe、DataCopy 和 ND2NZ DataCopy。

```python
QK_READY = 0
P_READY = 1
slot_cols = T.ceildiv(BLOCK_M * KV_TILE, 128) * 128 // BLOCK_M
score_pipe = T.QueuePipe("fa_mm1_stage1", shape=(BLOCK_M, slot_cols),
                         dtype="float32", capacity=4, fixed_slots=True, ordered_tokens=True)

# BMM1 逐列块写入 QK，最后发布整块。
for nr in T.serial(bmm1_chunks):
    # chunk_start、chunk_end 和 chunk_size 由当前列块决定。
    T.copy(S_L0[0:q_count, 0:chunk_size],
           score_pipe[0:q_count, chunk_start:chunk_end], gm_strides=(k_count, 1))
score_pipe.push(token=token, slot=gm_slot, stage=QK_READY)

# Vec1 逐行块读取 QK，完成 softmax 和 cast 后写入紧密排列的 P。
score_pipe.pop(token=token, stage=QK_READY)
p_dst = score_pipe.view(shape=(q_count, k_count), dtype=C_TYPE)
for vi in T.serial(T.ceildiv(q_count, VEC1_S1_BLOCK)):
    lo = vi * VEC1_S1_BLOCK
    hi = T.min(lo + VEC1_S1_BLOCK, q_count)
    T.copy(score_pipe[lo:hi, 0:k_count], S_UB[0:hi-lo, 0:k_count],
           gm_strides=(k_count, 1))
    # exp_s 是这个行块的 softmax 中间结果。
    P_UB = T.compute.cast(exp_s, dtype=C_TYPE, round_mode=CAST_MODE)
    T.copy(P_UB[0:hi-lo, 0:k_count], p_dst[lo:hi, 0:k_count])
score_pipe.push(token=token, slot=gm_slot, stage=P_READY)

# BMM2 读取 P 后，同槽才能交给下一轮 BMM1。
score_pipe.pop(token=token, stage=P_READY)
p_src = score_pipe.view(shape=(q_count, k_count), dtype=C_TYPE)
T.copy(p_src, P_L1[0:q_count, 0:k_count])
```

槽按最大 QK tile 分配，尾块 P 的行距取实际 `k_count` 个半精度元素。Vec1 按行从前往后处理，每块 P 写回前已读完它会覆盖的 QK。跨 token 复用同槽时，首个 QK 写等待上一轮最后一个 P 读结束，另一个 ping/pong 槽可以并行。[FlashAttention 算子 DSL](../../ops/eng/flash_attention/a2a3_ascend_c/dsl.py)

原生 FA 按 query 和 KV 的循环顺序推进 `taskId`。DSL 的整数 token 对应该顺序，因此这里启用 `ordered_tokens=True`。例如同槽先后用于 token 12、19，即使 19 的输入先就绪，槽仍留给 12；12 取得后可以继续发布 P，最后一个读者用完才轮到 19。对于只用 token 标识独立 tile 的 pipe，保留默认的就绪顺序。

## 检查清单

- 从原生分配列出 workspace 的槽数、单槽 shape、dtype 和每核/每组的分配范围。核对生产者和消费者的物理字节区间，包括共享 allocation、行距、对齐和尾块。
- 固定槽由生产者通过 `push(token=t, slot=s)` 指定。检查源、目的及临时切片。对 pipe 执行 `T.copy` 时不得另传 `slot`、`gm_slot`、`workspace_slot` 或 `gm_allocation`。Ascend C 搬运原语也应使用相同的物理 allocation 和槽，保留原生布局需要的 `gm_strides`。
- 逐个 token 对照实际写者和逻辑读者。一个读者用 Queue；两个或更多读者用 Broadcast 并传不同的整数 `consumer`。覆盖单读者、成对复用和奇数尾组，回放后检查所有已消费 token 均已释放。多个写者还应核实各自写入的范围及部分结果的累积方式。
- 在单 CV 组和多个 CV 组下检查匹配。使用 `same_cv_group` 时，同一份数据的生产者和读者必须位于同一组；全局共享缓冲的绑定范围按原生分配确定。
- 对深度为 N 的循环缓冲，至少跑 N+1 个 tile。核对计划里的独立交接次数及槽号，再看事件中同槽下一次首写是否等到旧数据的最后一次读完，其他空槽是否仍可使用。
