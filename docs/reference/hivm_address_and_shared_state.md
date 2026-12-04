# HiVM 地址与共享状态

HiVM adapter 将 GM 视图转换为带物理地址描述的 MIR；backend 使用逐次访存区间计算 L2 复用概率。adapter 不根据 kernel 名称或实测时间填写命中率。

## GM 地址契约

`TensorRef.physical_address` 经 `TensorRegion.attrs` 传递到事件绑定器：

| 字段 | 含义 |
|---|---|
| `gm_allocation` | 底层 buffer 的稳定身份；同一 MIX launch 的对应 AIC/AIV 参数归一 |
| `gm_parameter` | 原始 ABI 参数身份，用于选择输入元数据 |
| `gm_base_offset` | 参数 aligned pointer 在共享 allocation 内的字节偏移 |
| `gm_byte_offset` | 相对参数 aligned pointer 的视图字节偏移 |
| `byte_strides` | 各维字节步长 |
| `gm_selection` | 运行时条件及两个候选 descriptor |
| `gm_address_error` | 无法确定地址的原因 |

物理位置为 `gm_base_offset + gm_byte_offset + Σ(index[d] * byte_strides[d])`。

`reinterpret_cast` 使用新 offset/stride 重设视图，不重复叠加源视图 offset；`subview` 根据源 stride 组合偏移。cast、合法 reshape 和条件视图保留底层身份。逻辑 `TensorRegion.base/offsets` 继续用于已有依赖关系，不由 allocation 标识替换。

事件展开时绑定循环及运行时标量表达式。非空 HiVM GM 搬运缺少 descriptor、地址无法求值或布局不支持时明确报错，不退回零偏移。非 HiVM 路径保留原地址处理方式。

## 本地存储视图与条件选择

UB/L1/L0 视图通过 `hivm_local_view` 保留 `root`、`byte_offset`、各维字节 `strides` 和 `shape`。`arith.select` 及 if 的张量结果保存两个候选视图，在事件绑定时选择实际 allocation；不再创建一个与两个输入无关的新存储身份，也不使用伪造 offset 区分双缓冲 bank。

本地 `subview` 按源字节 stride 累加起点，并把切片 step 传给嵌套视图。事件依赖采用字节覆盖区间；跨步视图使用保守包围区间，可能多等待，但不会漏掉其覆盖范围内的生产者。VF 形参使用同一个视图计算根 allocation 和精确字节起点；动态 allocation 在外层执行环境中绑定后交给 VFSim。逻辑 shape 仍用于计算量，不替换成依赖包围区间大小。

## 标量整数转换

`scalar_cast.integer_cast_expr` 从转换语句读取源/目标位宽，按当前 Ascend 的 64 位 index ABI 生成截断、符号扩展或零扩展表达式。`trunci` 不能直接返回输入，例如 `257:i64 → i8 → index` 的边界为 1；`extui` 和 `extsi` 必须区分。未知签名、错误的扩展/截断方向、没有 index 端点的 index_cast 明确报错。

此契约仅针对支持的标量整数转换，不表示整个标量解释器已实现所有 MLIR 操作的位精确执行。

## 外部输入

通过 `hivm_to_eng_sim(..., param=param)` 传入已有参数对象。`param.tensor_data` 可提供由输入 tensor 内容决定的索引、循环边界等元数据，键为 ABI 参数名（如 `arg4` 或 `%arg4`）。这些值必须来自对应 launch 的实际输入或可证明等价的生成公式，不能从硬件耗时反推。

可选的 `param.gm_allocations` 表达跨参数别名，例如：

```python
param.gm_allocations = {
    "arg0": {"allocation": "shared_buffer", "byte_offset": 0},
    "arg1": {"allocation": "shared_buffer", "byte_offset": 1024},
}
```

未提供别名映射时按 ABI 参数区分 allocation。`tensor_data` 数组从各自参数指针起点索引；不得再次将 `gm_base_offset` 加到数组下标。

对已绑定的一维连续 int32/int64 GM→UB 搬运，解释器保存该次元数据快照，供后续标量 load 使用。越界报错；未知 VF 写使旧映射失效。该机制不是任意 UB/VF 数值解释器，不能覆盖非连续元数据搬运或任意向量写后的值。

## 同步与共享状态

flag/pipe barrier 采用 HiVM 指定的来源和目标流水。AIC/AIV 通过共享状态执行器处理支持的 SSBuffer load/store 及 block set/wait，按同步可见性更新后续标量求值。无法确定的 runtime 输入仍需显式绑定，不能把所有未解析值视作共享状态已解决。

## L2 接入与范围

使用既有 `L2CacheModel.SDCM` / L2 配置入口；配置与使用条件见[工程仿真策略](engineering_policy.md)，复用距离计算见 [L2 SDCM 实现](../../core/backend/evaluation/l2_sdcm.py)。GM 读写、DMA/FixPipe 使用统一物理区间历史，按事件时间推进 SDCM。相同 partition 和相同物理小区间可共享不可变对象，但每次动态访问仍独立计数。

资源保护分别约束单次搬运的展开量（100 万）、全局物理块（400 万）和 partition 引用（800 万）；这些是实现预算，不是硬件 cache line 或命中率参数。

HiVM 当前代表性 CV group 的预测不等于完整 grid 的共享 L2 访问流。950PR 配置中的 SDCM 容量/相联度沿用 910B1 参数，尚不能视作 950PR 硬件标定值。准确率验证还需要对齐二进制、launch grid、输入以及 cold/warm 条件。

关闭 SDCM 的快速 profile 缓存会将求值后的嵌套元数据冻结为不可变签名；已求值字符串不会再次解释，输入内容变化会改变签名。

## 回归测试

在具备项目依赖的环境中执行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/core/frontend/adaptor/hivm \
  tests/ut/core/backend/evaluation \
  tests/ut/core/arch
```

测试使用内联 IR 与构造输入，覆盖不同块不命中、真实别名复用、view 地址组合、元数据快照、未知地址拒绝、AIC/AIV 同步和 canonical 表示等价性，不依赖某台远程机器的 dump 或 profiling 目录。

## VF 控制流与公共入口边界

HiVM 局部物理视图由 HiVM adaptor 构造，公共 TensorRef 转换不再对 TTIR/PyTorch 输入强制附加该描述。MIR 定向流水同步以 `src_unit`、`dst_unit`、`flag_id` 或 `barrier_units` 为执行契约，原始 `sync_type` 只用于诊断。

VF lowering 在收集 intrinsic 前绑定可确定的标量实参，解析结构化循环次数并裁剪常量条件分支。未知循环上界、未知条件以及尚未支持的带返回值条件分支明确报错；不按一次循环估计，也不顺序执行两个分支。已有可恢复的定次数 CFG 循环继续支持。已知零次循环/空函数体产生空 VF、零计算量和空内存 effect；缺失 VF dump 则仍保留原有缺失体诊断。

VF 地址中的 LLVM trunc/sext/zext 与 arith 整数转换共用位宽语义，不能按恒等映射处理。

依赖检查以区间索引筛选候选，再按原有完整 footprint 判断重叠。未知或不同坐标域保持保守。只在新访问完整覆盖旧访问且已建立完成依赖时收敛历史；MIX 审计通过每条完成依赖链的时钟摘要判断可达性，ISSUE 边不提供完成顺序。


### 检视补充修复（2026-10-23）

未恢复的 `cf.cond_br` / `llvm.cond_br` 会在提取 intrinsic 前明确拒绝，检测不依赖基本块是否使用 `^bb` 前缀；带目标参数的分支也不能绕过检查。尚不支持的 switch 同样报错。可恢复的标准定次数 CFG 循环继续保留原有支持。

轴坐标依赖索引为每一维维护起点和终点树，以端点秩查询计算候选数量，选择候选最少的一维后再进行完整 footprint 检查。沿任意单维的非重叠分块不再扫描全部历史。不同坐标域、未知几何仍保持保守；该索引不承诺任意高维数据分布的最坏情况复杂度。MIX 完成链摘要仍按事件保留，尚未实现所有时钟历史的有界回收。

仿射表达式折叠位于 `core.common.affine_expr`，VF 后端不再反向导入 HiVM 前端的私有地址函数。


## 索引规约、向量属性与 metadata 控制数据

`ts.reduce_max_with_index` 输入为 `src` 和可选 `indices`，输出为 `value`、`index`。
不传 indices 的旧单输入形式仍有效。indices 必须与 src 的 shape 对应，dtype 与
index 输出相同且为 INT32/INT64；两份输入都声明 READ effect，输出分别声明 WRITE。
HiVM `indices(...)` 直接转换为第二个 MIR 输入，通用依赖调度无需识别 HiVM 名称。

成本模型仍为 approximation：value max、compare/select、index reduction 使用既有
向量 profile 估算，不执行张量数值。无 indices 时补计 source 大小的位置生成 pass；
有 indices 时直接使用输入标签，不计生成 pass。INT64 选择按真实字节宽度计 repeat，
index reduction 按两个 INT32 profile word 近似；不宣称这是校准过的 64 位指令序列。
这会增加原来漏计的位置生成工作，也避免把提供的 indices 当作无需等待的数据。

HiVM varange 省略 offset 时 start=0。strides 逐项解析；多个 stride 的多维仿射序列
无法用当前 ts.range 的单一 step 表达，明确报不支持，不能拼成虚构 SSA 名称。
目前 range 成本只消费 shape/dtype，不能据此前错误属性断言原延迟数值一定偏小。

带 permutation 的 TRANSPOSE v1 是 16×16 tile completion cost 近似。模型结果显式
返回 approximation 状态，dispatcher 将 real 注册状态降为实际近似状态，之后再做
strict 检查。该机制不提升已有非 real 状态。无 permutation 的旧分支和显式 v0
保持原状态与成本；普通诊断会记录新近似分支。

extract_strided_metadata 的 rank-zero base 保留源控制数据的底层符号，但 offset=0、
strides=[]。源视图的 offset/strides 由独立 metadata 结果传递给 reinterpret_cast，
避免丢失 tensor_data 关联或重复叠加偏移。该修复只涉及已有控制数据读取，不增加
一般张量执行能力，也不扩展根输入复杂物理布局的解释。
