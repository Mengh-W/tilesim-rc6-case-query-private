# aclnnMlaPreprocessV2 Torch Modeling Audit

## 通路结论
- 通路分类：`unsupported`。tilesim torch chain 当前没有 `aclnnMlaPreprocessV2`、`MlaPreprocessV2`、`mla_preprocess_v2` 或对应 PyTorch aten/composite 名称的可用入口。
- pytorch_examples 是否可达：不可达。`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 未发现 `MlaPreprocessV2`/`mla_preprocess` 相关示例。
- golden_adapter 是否可达：不可达。本轮在 `/Users/zzh/Documents/ATK_CIDA-main` 未找到 `aclnnMlaPreprocessV2` 或常见命名变体。
- op_mapper/expansion 是否可达：不可达。`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch` 未注册该算子或近似别名。
- 是否仅存在后端 OpType：否。tilesim 中只搜到 engineering model 的 `MultiHeadLatentAttention`、`RINGMLAPrefillBF16Kernel`、`FusedInferAttention` MLA layout 相关项；这些不是 torch-chain theoretical modeling 路线，按本流程不计为可达建模。
- 别名/命名判断：`aclnnMlaPreprocessV2` 是 CANN/ops-transformer 自定义融合 ACLNN 算子，不是普通 `aten.*` 单算子；不能仅通过添加 `ATEN_ALIASES` 安全覆盖。

## Golden/示例入口

本轮未发现 tilesim 可直接使用的 golden_adapter 入口。

本地 CANN 示例入口：

- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2/examples/test_aclnn_mla_preprocess_v2.cpp`
- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2/docs/aclnnMlaPreprocessV2.md`

CANN 示例通过两段式 ACLNN 接口调用：

```text
aclnnMlaPreprocessV2GetWorkspaceSize(...)
aclnnMlaPreprocessV2(workspace, workspaceSize, executor, stream)
```

示例 shape 片段显示这是推理 MLA 前处理融合路径，例如 `input=[tokenNum, hiddenNum]`，`wdqkv=[2112, hiddenNum]`，`wuq=[headNum * 192, 1536]`，cache 输出由 `cacheMode` 决定。

## tilesim 当前建模数学语义

当前 tilesim torch chain 没有该算子的数学建模：

```text
aclnnMlaPreprocessV2 -> unsupported
```

没有旧 op chain，也没有可从 `op_mapper` 或 `expansions` 触发的 `TileOpCode` 序列。

需要特别区分：

- engineering model 中的 `MultiHeadLatentAttention`/`FusedInferAttention` MLA layout 只表示工程成本模型中的另一类高层 attention 估计。
- 这些路径不从 PyTorch frontend/golden_adapter 进入，也不提供 `aclnnMlaPreprocessV2` 的多输出、量化、ROPE、cache 写入语义。
- 因此不能把 engineering model 的存在写成 torch chain 支持。

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2/docs/aclnnMlaPreprocessV2.md`
- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2/op_host/mla_preprocess_v2_def.cpp`
- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2/op_host/mla_preprocess_v2_infershape.cpp`
- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2/op_kernel/mla_preprocess_v2.cpp`
- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess/op_kernel/mla_preprocess_fp16.h`
- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess/op_kernel/mla_preprocess_bf16.h`
- `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess/op_kernel/mla_preprocess_no_quant.h`

文档给出的主流程：

```text
input
  -> RmsNormQuant(gamma0, beta0, quantScale0, quantOffset0) 或 Quant
  -> MatMul(WDQKV)
  -> split

query 支路:
  -> RmsNormQuant(gamma1, beta1, quantScale1, quantOffset1)
  -> MatMul(WUQ)
  -> split
  -> MatMul(WUK) 输出 q^N/qOut 的 NOPE 部分
  -> ROPE(cos, sin) 输出 q^R/qRopeOut

key 支路:
  -> split
  -> RmsNorm(gamma2)
  -> ReshapeAndCache(slotMapping) 输出 k^N/kvCacheOut
  -> ROPE(cos, sin)
  -> ReshapeAndCache(slotMapping) 输出 k^R/krCacheOut
```

RMSNorm/量化核心可抽象为：

```text
rms = sqrt(mean(x * x) + epsilon)
norm = x / rms * gamma + beta
quant = cast_to_int8(norm / quantScale + quantOffset)
```

`doRmsNorm=false` 时第一段对输入只做 Quant，不做 RMSNorm。

ROPE 核心可抽象为偶/奇或前后半维旋转：

```text
rope_even = x_even * cos - x_odd * sin
rope_odd  = x_odd  * cos + x_even * sin
```

`cacheMode` 改变输出形态：

- `cacheMode=0`：`qOut=[tokenNum, headNum, 576]`，`kvCacheOut` 与 `kvCache` 同形；`qRopeOut/krCacheOut` 不输出。
- `cacheMode=1` 或 `3`：`qOut=[tokenNum, headNum, 512]`，`qRopeOut=[tokenNum, headNum, 64]`，`kvCacheOut/krCacheOut` 与输入 cache 同形或按 NZ cache 格式输出。
- `cacheMode=2`：`qOut` 和 `kvCacheOut` 为 INT8/NZ 相关输出，并额外使用 `ctkvScale/qNopeScale` 做输出量化。

kernel 入口 `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2/op_kernel/mla_preprocess_v2.cpp` 没有独立重写 V2 数学，而是 include 旧 `mla_preprocess` kernel，并按 `TILING_KEY` 选择：

```text
CACHE_MODE_KVCACHE / CACHE_MODE_KROPE_CTKV / CACHE_MODE_INT8_NZCACHE / CACHE_MODE_NZCACHE
DataFormat::ND / DataFormat::NZ
MLAOperation(...).ProcessCube()
MLAOperation(...).ProcessVector()
```

其中 `ProcessCube()` 负责 W8A8/EinSum 类 matmul 阶段，`ProcessVector()` 负责 RMSNormQuant、ROPE、cache scatter/reshape 和 INT8 输出量化等 vector 阶段。

源码风险/待确认：

- `mla_preprocess_v2_infershape.cpp` 中 `qDownOutShape->SetDimNum(2)` 后又对 `qOutShape` 设置 `tokenNum/1536`，看起来像 `qDownOut` shape 写入对象的笔误；本报告不据此建立建模语义。
- 文档对 `wdqDim` 的说明与 `op_def` 默认值/示例值存在不一致：文档表格处写预留且目前只支持 `1536`，`op_def` 默认值和示例使用 `128`。需要以真实发布版本或运行样例进一步确认。

## 差异分析
- 差异等级：`P3`。主要问题是 route 缺失；不是已有建模数学错误。
- 缺失语义：
  - 没有 torch/golden 前端入口。
  - 没有多输出 fused op 的表达：`qOut`、`kvCacheOut`、`qRopeOut`、`krCacheOut`、`qDownOut`。
  - 没有 cache in-place/alias 和 `slotMapping` scatter 写入语义。
  - 没有 `cacheMode`、`quantMode`、`doRmsNorm`、`qDownOutFlag` 分支。
  - 没有 ROPE、两段 RMSNormQuant、三段 matmul/EinSum、INT8/NZ cache layout 转换的组合建模。
- 对建模的影响：
  - 当前 tilesim torch chain 无法通过该算子名估计其理论 op chain 或 latency。
  - 若粗暴映射成单个 `MATMUL` 或单个 attention/MLA 工程模型，会漏掉 RMSNormQuant、ROPE、cache scatter 和多输出 shape/dtype，语义误差会是 P0/P1。

## 修改方案
- 修改文件：本轮不修改代码，仅新增审计报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_mla_preprocess_v2_torch_modeling.md`。
- 新 op chain：无。本轮没有新增 `op_mapper`/`expansion`。
- 兼容性说明：
  - 不新增 `TileOpCode`。
  - 不触碰 engineering model。
  - 不把工程模型里的 MLA/FIA 路径当作 torch chain 支持。

如果后续明确要做近似建模，建议先新增一个显式 fused ACLNN/golden_adapter 入口，而不是挂到普通 PyTorch aten alias。一个保守近似链路至少应表达：

```text
MUL -> REDUCE_SUM -> DIVS -> ADDS -> SQRT/RSQRT -> BROADCAST -> MUL -> ADD
-> DIVS/MULS -> ADDS -> CAST
-> MATMUL
-> SPLIT/SLICE
-> MUL -> REDUCE_SUM/MATMUL/EinSum
-> ROPE(MUL/SUB/ADD)
-> GATHER/INDEX_PUT or SCATTER cache write
-> optional CAST/quant/layout transform
```

这仍然只是语义近似；要更准需要明确 `cacheMode` 和 dtype/format 分支。

## 新老建模对比
- shape/dtype/attrs：未提供用户指定 shape。本轮参考 CANN 文档/示例中的推理 MLA 典型约束：`input=[tokenNum, hiddenSize]`，`tokenNum<=256`，`hiddenSize=2048..10240` 且为 256 倍数，`headNum in {16,32,64,128}`，`cacheMode in {0,1,2,3}`，`quantMode` 当前主要支持 `0`。
- 旧建模链路：

```text
unsupported
```

- 旧建模 latency：无可运行 torch-chain route，未采集。
- 新建模链路：

```text
unsupported
```

- 新建模 latency：无代码修改，未采集。

## 验证

已运行搜索验证：

```text
rg -n "MlaPreprocessV2|MLA|mla_preprocess|mlapreprocess|MlaPreprocess|aclnnMla" examples/api/operator_api/pytorch_examples core/frontend/adaptor/pytorch core ops/theoretical_model
rg -n "MlaPreprocessV2|MlaPreprocess|aclnnMla|mla_preprocess|MLA_PREPROCESS|mla preprocess" /Users/zzh/Documents/ATK_CIDA-main
rg -n "MlaPreprocessV2|MlaPreprocess|aclnnMla|mla_preprocess|MLA_PREPROCESS|Mla.*Preprocess|preprocess.*mla" /Users/zzh/Documents/ops-nn /Users/zzh/Documents/ops-math /Users/zzh/Documents/ops-transformer
```

结果：

- tilesim torch frontend/examples/theoretical model 未发现可达 route。
- ATK_CIDA 未发现 golden route。
- 本地 CANN 在 `/Users/zzh/Documents/ops-transformer/attention/mla_preprocess_v2` 找到 API 文档和源码。

本轮只新增 Markdown 报告，没有修改 Python 代码；未运行 `py_compile`。未运行 pytest。

## 结论/待确认

`aclnnMlaPreprocessV2` 当前在 tilesim torch chain 中不支持，分类为 `unsupported/P3`。本地 CANN 源码显示它是高度融合的推理 MLA 前处理算子，包含 RMSNormQuant、W8A8/EinSum matmul、ROPE、cache scatter/reshape、多输出和 `cacheMode`/`quantMode` 分支。

本轮不建议新增普通 `op_mapper` alias 或单 op 粗模型；在没有明确 frontend/golden_adapter 入口和多输出/cache 写入抽象前，新增建模很容易把语义建错。后续若要支持，应作为显式 ACLNN fused op route 设计，并先限定 `cacheMode`、dtype、format 和是否输出 `qDownOut`。
