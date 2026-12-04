# A5 算子建模示例与常见错误

## 逐行 ReLU 的任务划分与尾块

按源码交接数据的粒度划分 task。假设每个 AIV 任务实例负责一行，按块执行 `DataCopyPad → Relu → DataCopyPad`，每轮复用同一对输入、输出 UB 缓冲。各行可以独立调度，因此把行号放进 grid，把行内分块留在循环中。task、grid 和核绑定的定义见[通用 DSL 参考](../../../reference/dsl_api_reference.md#task-与-grid)。

```python
from core.frontend.dsl import T

ROWS, WIDTH, TILE = T.define_symbol(3)


@T.prim_func
def row_relu(x: T.Tensor((ROWS, WIDTH), "float16"),
             y: T.Tensor((ROWS, WIDTH), "float16")):
    with T.task("relu_row", grid=(ROWS,), core_type="AIV") as row:
        x_ub = T.alloc.ub((TILE,), "float16")
        y_ub = T.alloc.ub((TILE,), "float16")
        for tile in T.serial(T.ceildiv(WIDTH, TILE)):
            start = tile * TILE
            end = T.min(start + TILE, WIDTH)
            valid = end - start
            T.compute.data_copy_pad(
                x[row:row + 1, start:end], dst=x_ub[0:valid],
                overload="ext_params", block_count=1, block_len=valid * 2,
                src_stride=0, dst_stride=0,
            )
            T.compute.relu(x_ub[0:valid], dst=y_ub[0:valid])
            T.compute.data_copy_pad(
                y_ub[0:valid], dst=y[row:row + 1, start:end],
                overload="ext_params", block_count=1, block_len=valid * 2,
                src_stride=0, dst_stride=0,
            )
```

将 Wrapper 的 `operator_dsl` 指向 `row_relu`，在 `_dynamic_shape_assign()` 绑定 `ROWS=2, WIDTH=160, TILE=128`。每行的两轮分别处理 128 和 32 个 FP16 元素。UB 按 128 个元素分配，传给 Relu 和两次搬运的切片只覆盖本轮有效元素。在本例的 `ext_params` overload 中，`block_len` 以字节计。尾块的读入和写回各为 64 B。若继续传 `TILE * 2`，DMA 参数就会把尾块记为 256 B。[A5 Wrapper 的符号绑定](../../../../ops/eng/dynamic_mx_quant/a5/operator.py)

要单独复核这段 DSL，可将 `row_relu` 和下面的代码保存在仓库根目录的同一个 Python 文件并运行。两个行实例各执行两轮，`result.tuning_result["event_summary"]["op_counts"]` 应有 8 次 `data_copy_pad`、4 次 `relu`。`result.data_transfer` 的 `GM_2_UB` 和 `UB_2_GM` 应各为 `2 × (128 + 32) × 2 = 640 B`。

```python
import tilesim as ts

result = ts.simulate_operator(
    row_relu, dynamic_shape={"ROWS": 2, "WIDTH": 160, "TILE": 128},
    target=ts.BuiltinHardwareTarget(ts.ArchName.N950PR_9579, aic_core_num=1, aiv_core_num=2),
    costmodel_selection=ts.CostModelSelection(suite=ts.CostModelSuite.ASCEND_C_API, fallback_suite=None),
)
```

## 按源码选择搬运和计算原语

| 源码情形 | 建模写法与可观察的错误 |
| --- | --- |
| 公开搬运 API | 将 DataCopy、DataCopyPad、LoadData、Fixpipe 映射到对应的 `T.compute.*`，保留 overload、参数和目的切片。若把上例的 DataCopyPad 改成 `T.copy`，即便流量仍为 640 B，该处也会生成通用 COPY，丢失 DataCopyPad 的参数和计费。核对 MIR 操作和实际命中的 handler。[目的切片回归](../../../../tests/ut/core/frontend/dsl/test_ast_to_mir.py) |
| Split-M 的分段 LoadData | 按每段源行和目的偏移写出 LoadData，再核对 MMAD 读取的 L0A/L0B 区间。把多段折成一次等字节数的搬运，会丢失这些偏移和实际调用数。[Lightning Indexer 的 LoadData 检视](https://github.com/tilesim/tilesim/pull/158#discussion_r4737234389) |
| 双层 K 循环的首块初始化 | A5 MatMul 当前传入 `init=(k1 == 0 and k0 == 0)`，循环体只生成一条 `accumulate=True` 的 MMAD。复用这段代码时，按两个下标显式区分首块和后续块，检查两个分支的 MIR 分别为 `accumulate=False`、`accumulate=True`。[A5 MatMul 实现](../../../../ops/eng/matmul_l0/a5/dsl.py) · [通用分块写法](../../../guides/dsl_programming_guide_cn.md#cube--matmul-模型) |

### 显式 VF

DynamicMxQuant 在 AIV task 中声明寄存器和谓词，用 `with T.vf(...)` 包住 Reg/MicroAPI 指令。从 `T.vinst.vlds` 的输入 UB 切片追到寄存器计算，再核对 `T.vinst.vsts` 的目的 UB、指令 form 和尾块写回区间。对于由公开 Vector API 的 handler 展开的调用，若又用显式 VF 表达同一段工作，就会重复计费。[DynamicMxQuant 实现](../../../../ops/eng/dynamic_mx_quant/a5/dsl.py) · [VF 语义与编译边界](vf_semantic_alignment.md)

## 两个 BMM 共用一份 L1 tile

沿 kernel 找到实际写入的缓冲以及每个读者。若 AIC 通过共享 UB 向 AIV 交接结果，就在该 UB 上建模读写。若源码经过 GM workspace，还要计入 GM 的写回和读入。下例用通用 `T.copy` 简化 KVQuant 的 L1 搬运，仅验证 `BroadcastPipe` 的交接结构。每个 tile 分两段写入同一槽，两段都写完才可供 BMM 读取。[KVQuant 实现](../../../../ops/eng/kv_quant_sparse_attn_sharedkv/a5/dsl.py) · [共享 L1 的检视](https://github.com/tilesim/tilesim/pull/151#discussion_r4610312508)

假设一个 CV 组处理三个 tile，使用两个 L1 槽，原生循环按 tile 序号依次复用同一槽，因此示例启用 `ordered_tokens=True`。BMM1 读取全部三个 tile，BMM2 仅读取前两个，各 tile 发布时的读者数依次为 2、2、1。[尾组读者数的检视](https://github.com/tilesim/tilesim/pull/151#discussion_r4716469313)

```python
from core.frontend.dsl import T


@T.prim_func
def shared_tile(src: T.Tensor((3, 32), "float16")):
    p = T.BroadcastPipe("kv_l1", shape=(32,), dtype="float16", mem_loc="L1",
                        capacity=2, fanout=2, bind="same_cv_group",
                        fixed_slots=True, ordered_tokens=True)
    with T.task("load", grid=(3,), core_type="AIC") as t:
        for part in T.serial(2):
            lo = part * 16
            T.copy(src[t, lo:lo + 16], p[lo:lo + 16])
        p.push(token=t, slot=t % 2, fanout=T.min(2, 3 - t))

    with T.task("bmm1_load", grid=(3,), core_type="AIC") as t:
        p.pop(token=t, consumer=0)
        k = T.alloc.l0b((32,), "float16")
        T.copy(p[0:32], k)

    with T.task("bmm2_load", grid=(2,), core_type="AIC") as t:
        p.pop(token=t, consumer=1)
        v = T.alloc.l0b((32,), "float16")
        T.copy(p[0:32], v)
```

| 若模型这样写 | 如何发现问题 |
| --- | --- |
| 第一段搬入后就在 `for part` 内发布 | 此时 L1 只有前 16 个元素就绪，通道操作也会被循环校验拒绝。本例在两段都搬完后发布一次。若源码按段交接，应把段号放进 task grid，让每段独立发布。[分段交接的检视](https://github.com/tilesim/tilesim/pull/151#discussion_r4717237772) |
| 两个 BMM 都用 `consumer=0`，或尾 tile 仍发布 `fanout=2` | 对照两个读者的 grid。前两个 tile 各有两名不同读者，尾 tile 只有 BMM1。重复编号或多报尾块读者都会导致建图失败。 |
| 为 BMM1、BMM2 各自从 GM 搬一次 | 期望 GM 读入 `3 × 64 = 192 B`，L1 向 L0B 送出 `(2 + 2 + 1) × 64 = 320 B`。若两者都从 GM 取，前两个 tile 的 GM 读入会重复计量。 |

将 `shared_tile` 和下面的代码保存在仓库根目录的同一个 Python 文件并运行。`EventEvaluator` 使用固定的 COPY 耗时检查一个 CV 组的槽 0。两个读者分别在 3.0、4.0 完成对 tile 0 的读取，tile 2 的第一段在 4.0 开始覆盖。带实际绑定区间的同槽回绕断言见[验证示例](validation.md#导出和读取-trace)。

```python
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.verifier import verify_module

module = dsl_to_mir(shared_tile)
verify_module(module)
func = module.funcs[0]
plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
bound = EventEvaluator(execution_plan=plan, retain_events=True).run_func(func)
for event in bound.events:
    for region in (*event.reads, *event.writes):
        if region.attrs.get("workspace") == "kv_l1" and region.attrs.get("workspace_slot") == 0:
            timing = bound.timings[event.id]
            print(event.subtask_id, region.offsets, region.sizes, timing.start, timing.end)
```

在严格的 `ASCEND_C_API` 套件下，通用 COPY 会分派到要求 UB 操作数的 A5 Copy handler，示例首笔 GM→L1 会被拒绝。要验收真实算子的搬运时延，按源码改用对应的公开搬运 API，并从 Wrapper 核对实际成本请求。

通道签名、token 与 slot 的取值见[通用 DSL 参考](../../../reference/dsl_api_reference.md#跨-task-通道)。实际 kernel 中的三槽轮换和同槽原地转换分别见 [KVQuant 的 L1 三缓冲](../../../guides/cv_pipe_modeling_guide.md#kvquant-的-l1-三缓冲)和 [FlashAttention 的同槽分阶段发布](../../../guides/cv_pipe_modeling_guide.md#flashattention-的同槽分阶段发布)。
