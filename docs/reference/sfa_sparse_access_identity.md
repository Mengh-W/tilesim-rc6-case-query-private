# SFA 稀疏地址与搬运

SFA 在算子输入准备阶段把 `sparse_indices_values`、可选 `block_table_values` 和各 batch 的实际长度转换为 KV 物理行。BSND 保留 batch 内的 padding，TND 用累计长度划分 batch；分页 KV 先查页表，再加块内偏移。长度和候选边界在展平前校验。

紧凑任务编号通过 `ACTIVE_QUERY_ROWS` 对应原 query 行。Query/RoPE 读取、候选查找、输出写回共用此映射；padding 初始化使用有效行的补集。无效 query 的占位索引不参与解析。

DSL 使用已有 `T.compute.data_copy_pad`：双行按绝对物理行距计算源 stride，从较小地址开始搬运。Key 的 stride 为负（重复行）或达到 `INT32_MAX` 时，Key 和 RoPE 均拆为两条单行指令；单行尾部只搬一行。该条件来自 AscendC arch35 的 `CopyInKvSparse`，stride 单位为字节。UB 目的 stride 保持 Key/RoPE 拼接布局。成本模型与 L2 地址展开消费同一条指令的搬运参数，无需 `gm_read_rows` 或单事件重复次数扩展。SFA 保持 plain 成本模型为主，缺少的 DataCopyPad 通过已有 AscendC suite 回退选择。

正式张量入口与字典入口采用相同的长度约定：

- 分页 KV 必须提供 `actual_kv_lengths` 的值。物理池容量和页表容量只用于边界校验。
- 多 batch TND 必须提供 `actual_q_lengths`，TND KV 还必须提供 `actual_kv_lengths`。累计长度单调，末端等于对应张量总长。
- 单 batch TND 可从压紧张量的总长推导；BSND 省略长度表示全长，有 padding 时应给出实际长度。

上述必填规则与是否提供稀疏索引无关。先检查必要长度，再检查长度边界和地址信息。长度已知、缺少稀疏身份时，原搬运形状保留，GM 起点为未解析符号；L2 关闭时仍可估时，SDCM 按既有 `on_unsupported` 策略报错或关闭建模，不虚构命中地址。

验证使用小型 BF16 输入，固定计算成本，只变化索引、布局、实际长度或页表；真实运行 DSL lowering、事件调度、搬运成本和 SDCM。检查 `[7,19]`、`[19,7]`、`[7,7]`、Key stride 小于和超过 `INT32_MAX` 的边界、奇数尾部、Split-G、BSND padding 和 TND 空 batch 的事件数、字节数与地址。
