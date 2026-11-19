# HiVM 工程仿真示例

## 原有完整算子示例

`hivm_eng_op_example.py` 读取 `input_example_engineering_hivm.json`，通过
`op_latency_predict` 运行 `hivm_code/` 下的完整算子。
原 JSON 已有 `input_dict` 配置，但没有演示读取控制 tensor 内容后改变循环次数。

## 运行时输入决定循环次数

运行新增示例（使用已安装 TileSim 依赖的 Python 环境，无需 NPU）：

```bash
cd /mnt/workspace/tilesim
python examples/api/operator_api/hivm_examples/hivm_runtime_inputs_example.py
```

脚本也支持从其他目录以绝对路径启动；结果以 JSON 输出到标准输出，不覆盖原示例结果。
在本次 A3 工作区验证时使用了已有的环境启动器：

```bash
/mnt/workspace/tilesim_rebase_20261013/python03h \
  /mnt/workspace/tilesim/examples/api/operator_api/hivm_examples/hivm_runtime_inputs_example.py
```

这个启动器属于机器环境，不是本示例依赖的仓库文件。

### 文件与输入含义

- `hivm_code/runtime_control.hivm.mlir`：手写的最小 HiVM adapter 示例，便于观察数据依赖；不是完整算子的编译 dump，也不是硬件性能基准。
- `runtime_input_bindings.json`：同一份 IR 的三组输入，保留同样的 tensor shape。
- `hivm_runtime_inputs_example.py`：调用 `hivm_to_eng_sim`，打印仿真结果，并校验实际逻辑搬运字节量是否符合输入对应的循环次数。

IR 参数的含义：

| IR 参数 | 含义 | 如何提供 |
|---|---|---|
| `%arg0: memref<3xi32, gm>` | 每组实际需要执行的 block 数，shape 始终为 `[3]` | `tensor_data["arg0"]` |
| `%arg1: index` | 本次处理前几个 group，示例范围为 0～3 | `input_dict["%arg1"]` |
| `%arg2: memref<128xf16, gm>` | 每次循环搬入 UB 的数据，shape 始终为 `[128]` | 本例控制流不读取其元素值，无需提供 `tensor_data` |

等价伪代码如下：

```python
for group in range(arg1):
    count = arg0[group]  # 从输入 tensor 读取实际值，不能由 shape 推导
    for block in range(count):
        load_gm_to_ub(arg2)  # 每次 128 * sizeof(fp16) = 256 B
```

循环次数是 `sum(arg0[:arg1])`，不是 `arg0.shape[0]`。
本例 `arg0` 的值须为非负整数；复跑真实 kernel 时应使用对应运行时实际内容。

### 绑定入口

```python
param = SimpleNamespace(
    input_dict={"%arg1": 3},
    tensor_data={"arg0": [2, 3, 4]},
    fast_mode=True,
)
result = hivm_to_eng_sim(mlir, backend, param=param)
```

本示例使用 HiVM pipeline 的 `param.input_dict` / `param.tensor_data`，与此前
37 项跑测绑定控制数据的方式一致。`runtime_input_bindings.json` 是本脚本的输入格式，
不是可以直接传给 `op_latency_predict` 的请求格式；不要将这里的 `tensor_data`
直接复制到原有 API JSON 中并假定已接通。

`input_dict` 绑定 SSA 标量值，`tensor_data` 提供内存中可被 `memref.load` 读取的元素。
adapter 保留读取和循环语义，pipeline 将 tensor 内容注入符号环境，执行器据此求出循环边界。
只传 tensor 指针或 shape 不能替代这些元素值，也不应该通过给内部 load 结果硬编码常量
来绕过运行时数据依赖。键名必须与当前 IR 的参数匹配，不能从另一个 dump 直接照搬。

### 验证结果

2026-10-27 在工作区基线 `feef5241` 上，以 `950PR_9579` 作为仿真目标运行：

| 名称 | `%arg1` | `arg0` 内容 | 内层循环次数 | 实际 `GM_2_UB` 逻辑字节量 | latency (μs) | AIV MTE2 (μs) |
|---|---:|---|---:|---:|---:|---:|
| three_groups_small_counts | 3 | `[1,1,1]` | 3 | 768 | 0.369673 | 0.065310 |
| three_groups_large_counts | 3 | `[2,3,4]` | 9 | 2304 | 0.537723 | 0.086081 |
| two_groups_same_counts | 2 | `[2,3,4]` | 5 | 1280 | 0.425690 | 0.072234 |

字节量是循环中显式 GM→UB load 的逻辑数据量，不等于缓存过滤后的外部 GM 流量，
也不表示已经包含所有标量 metadata 读取流量。脚本校验逻辑字节量，不断言固定时间值；
时间会随硬件配置、L2 策略、costmodel 及代码版本变化。
重复搬运的是同一块数据，因此不要期待 MTE2 时间与循环次数严格成正比。

### 与 37 项真实 case 的关系

- Flex Attention：`KV_NUM_BLKS` / `Q_NUM_BLKS` 等控制 tensor 决定遍历多少个稀疏块。
- Grouped Matmul：group-size tensor 决定每组分块数和任务分配。
- SWA：实际序列长度决定有效循环范围。
- block table 等索引内容可能只改变地址和缓存复用，不一定改变循环次数。

这里用循环内的搬运代表每个 block 的工作，不引入 VF 指令，以单独验证输入绑定与循环展开。
完整 kernel 可以在相同机制下包含矩阵或向量计算。该示例验证的是“数据内容会改变执行工作量”，
不能用来证明完整算子的时间预测精度，或推断逐元素 mask 一定节省指令时间。


## 原始 SSA 名称绑定与视图 metadata

普通 HiVM 输入的 `input_dict` 可以用原始 IR 中的标量 SSA 名称（带或不带 `%`）
为尚未求值的中间结果提供固定值。adapter 在给循环内部 SSA 添加作用域名称时，
同步传播显式绑定，用户不需要提供内部的 `__region...` 后缀。例如：

```python
input_dict = {"%arg6": 1, "%arg7": 1, "%arg8": 1, "%50": 0}
```

这表示给原始 `%50` 提供固定的标量估计，不表示执行了产生它的向量计算。
同一个原始名称若在多个词法作用域或入口中重复出现，该绑定应用于这些同名定义；
它也不是按循环迭代变化的值序列。数值相关分支的真实预测仍需要实际数据或相应建模。
不能将一个文件的 SSA 编号直接套用到其他文件。

普通 HiVM adapter 支持 `memref.extract_strided_metadata` 的 base、offset、sizes、
strides 多结果，并保留 base 对应的底层内存。metadata 的 offset/stride 使用元素单位，
转换为物理地址时使用字节单位；后续 `reinterpret_cast` 保留显式 stride 和偏移。

当 COPY 的所有输入、输出视图都能静态确定为非负尺寸且至少一维为 0 时，
adapter 消除该空搬运。周围的 set_flag、wait_flag 和 barrier 保留。
未知尺寸、负尺寸或输入输出是否为空不一致的操作不会被当作空搬运删除；
MIR 的原有校验规则不变。

### Structured vector operations

The memref-based HiVM path supports `vand`, `vor`, `vnot`, `varange`, `vcmp`,
`vsel`, `vgather`, `vtranspose`, `vdeinterleave` and
`vreduce<max_with_index_left>`. `bitcast` registers an equal-width typed alias;
it preserves the physical allocation and emits no compute instruction.

- `vcmp` preserves EQ/NE/GT/GE/LT/LE; omitted `compare_mode` means EQ, as in
  AscendNPU-IR `HIVMVectorOps.td`. Predicate `i1` is represented as BOOL.
- `varange` carries its offset and stride. Scalar vector operands are explicitly
  broadcast. `vgather` includes the separately written `indices(...)` as a read
  dependency and carries `gather_axis` (default: last dimension).
- `vtranspose` preserves the permutation. `vdeinterleave` preserves the channel
  count and selected channel; ALL_CHANNELS produces one operation per output.
- Indexed max has separate value/index writes and leftmost tie breaking. Its
  current frontend supports one reduction dimension. Temporary buffers are
  represented as read/write dependencies, not extra logical data operands.
- The two added MIR operations are `ts.deinterleave` and
  `ts.reduce_max_with_index`. The optional `start`/`step`, `axis`, and
  `permutation` attributes extend range, gather, and transpose respectively;
  existing callers retain their defaults.

These are performance models, **not numerical execution of vector kernels**.
Indexed max uses a max + compare/select + min-index cost approximation;
deinterleave uses an output-sized selection proxy. A materialized transpose
uses complete 16x16 VTRANS tile costs, including edge tiles. These approximations
are recorded in model metadata and have not been calibrated against these
HiVM kernels on hardware. Existing gather/bitwise profiles also remain
approximate. Source-to-source instruction counts need not equal modeled TileOp
counts (for example, scalar broadcast can add a TileOp).

TopK/Unique control flow that loads computed tensor values still needs concrete
`input_dict` bindings; adding vector mappings does not compute those values.
Unrecognized HiVM operations now emit a warning that predicted latency is
incomplete instead of being silently skipped. Consult the warnings and model
metadata before treating a returned latency as a complete or calibrated result.
