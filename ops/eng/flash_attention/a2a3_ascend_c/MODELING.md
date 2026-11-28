# FlashAttentionAscendC：910B1 校准与建模范围

> 2026-09-07 rebase 更新：当前代码已基于 `origin/dev_wxk/tilesim_refactor@b952bf07`。上游更换了 910B1 默认 vector/bandwidth 性能配置，本文此前的误差与通过率属于 rebase 前配置，不能直接代表当前默认精度。最新回归为 546 passed / 256 failed / 1 skipped；同一代码在测试进程中使用原性能配置时，这 256 个失败项全部通过。FA 接口、搬运与同步专项 51 项通过。

本模型已接入 A2/A3 `SoftmaxFlashV2`、DataCopy/DataCopyPad、Fixpipe 和 LoadData，FA 禁止默认回退。SoftmaxFlashV2/Cast/LoadData 在本机 910B1 有独立校准；GM/Fixpipe 仍使用现有带宽模型。**当前定位是可解释的性能模型；整算子精度尚未统一收敛，不能视为所有 A2/A3 FA 分支的高精度模型。** 最新接入验证见 [API_WIRING.md](API_WIRING.md)，前期硬件数据见 [REVIEW.md](REVIEW.md)。

## 环境与来源

- 硬件：本机 NPU 2，Ascend 910B1 / A2 / dav-c220，24 AIC、48 AIV；计时换算频率 1850 MHz。没有 A3 真机校准。
- API：实际 CANN 9.0.0，路径 `/home/zsh/Ascend/cann-9.0.0/cann-9.0.0`，直接编译 Ascend C kernel，ACL 加载执行。
- 整算子：系统目录 `/usr/local/Ascend/cann-9.2.0-beta.1` 的**包元数据为 9.1.0**，使用 ACLNN FlashAttentionScore。CANN 9.0.0 开发包不包含本机可执行的 FA 算子包，不能把两套版本写成一次同版本验证。
- 算子源码：`/home/zsh/code/cann/ops-transformer`，commit `f2e2e4cfc9a4e598b4651b2d136cf31854ca8725`，`attention/flash_attention_score/op_{host,kernel}/arch22`。安装包与该源码的精确构建对应关系未获证明；已通过 tiling key、核数、Cube 指令数与主要数据量核对锚点分支。
- 具体 API/算子源码位置见 [TILEOP_SOURCE_MAPPING.md](TILEOP_SOURCE_MAPPING.md)。本目录旧版文档中的 macOS 路径、双 lane 半行切分和 workspace 强制 L2 命中描述已失效。

## 支持契约

锚点为 dense、forward training、`s1s2_bn2gs1`、G=1、Dq=Dv、FP16/BF16，输出 attentionOut、softmaxMax、softmaxSum。校准整算子用例均为 BSND/FP16、scale=1/sqrt(D)、无 mask/dropout/PSE。

- S2 > 1024；默认 KV_TILE=1024。S2∈(1024,1040]，以及 D=64 且 S2∈[2049,2304] 的 nRatio 特殊分支明确拒绝。
- D 为 16 的倍数、D≤128、D≠96；更高优先级 SAB 等模板不在范围内。
- D≠64 时要求 S2%64=0，避免误入未实现的 BMM1 NZ 分支；D=64 时要求 S2%16=0，未建模的物理补齐尾块拒绝。
- 支持 query 行尾块和对齐的 KV 尾块。FP32/NZ/M1 statistics config、GQA、TND、causal/sparse、dropout、PSE、backward 等没有覆盖。
- BNSD 有形状归一化、L1 reuse guard 和 API 行间距参数（GM 行距 D；BSND 为 N×D）；MIR 仍使用统一逻辑坐标。该 layout 未做硬件精度验证。
- `block_m`、`kv_tile`、`bmm2_base_k` 等显式 override 只用于诊断，不能宣称为实际 host tiling。

## 逻辑 tiling 与核映射

默认 BLOCK_M=64；若 `B*N*ceil(S1/64)>设备 AIV 数`，升级为 128。`q_tiles=ceil(S1/BLOCK_M)`，`kv_tiles=ceil(S2/KV_TILE)`。对于 S1<64，逻辑分块数正确，但物理 host 的 alignedS1、尾块成本还未完全展开。

Host 首先取 `requestedAIV=min(total_q,deviceAIV)`，常规 split=ceil(total_q/requestedAIV)。dense L1 reuse 分支把 splitFactorSize 加倍，每个 CV group 处理一段连续 query blocks，两个 AIV 在每个 head/CV 边界内交替处理完整 query block。奇数尾块仅在有真实工作时计入 payload；源码的 fake-pair 控制消息没有单独计时。

`launch_aic/aiv` 与 `active_aic/aiv` 分开记录。后者指有真实算术 payload 的核。PMU 全核平均值应使用 launch 核数作分母；例如 B1/N8/S1=1024/D128 启动 24/48 核，真实 payload 使用 16/32 核。

## Task 与显式搬运

| Task | 实体 | 数量/作用 |
|---|---|---|
| load_k_pair / load_v_pair | AIC/MTE2 | 每个 head/CV 内相邻 query pair、每个 KV tile 各加载一次 K/V；不配对尾块加载一次 |
| bmm1_qk | AIC | 每 query/KV tile 一次；Q→L1→L0A，K L1→L0B，按 baseN=128(D>64)或256(D≤64)拆 MMAD/Fixpipe |
| vec1_first / mid / last | AIV | 每 query/KV tile；8 行左右 UB 子块：scale→FlashV2→CAST_ROUND→fa_mm1_stage1（P 视图） |
| bmm2_pv | AIC | 每 query/KV tile；P→L1→L0A，V L1→L0B，默认 baseK=128；累加后 Fixpipe→fa_mm2 |
| vec2_first / mid / last | AIV | 保存/重标定累计输出，最后除 sum、CAST_ROUND、写 attentionOut 和 softmaxSum |

| 存储 | 显式传输与依赖 |
|---|---|
| fa_mm1_stage1 | 同一固定槽 Queue 分两阶段发布同一 token。BMM1 发布 FP32 QK，Vec1 分行块读取，完成 cast 后通过半精度视图写回槽首并发布 P，BMM2 将 P 读入 L1 |
| fa_mm2 | BMM2 L0C→GM，Vec2 GM→UB，每条 lane 各有 ping/pong 两槽 |
| fa_vec2 | Vec2 累积状态，显式 UB↔GM，每条 lane 各有两槽 |
| max/sum/rescale | UB 状态、每行 8 个 FP32；QueuePipe 只传递引用和依赖 |
| K/V L1 cache | K 和 V 各用一条广播 pipe。成对 query 共享一次加载，单 query 在同一条 pipe 上以 `fanout=1` 发布，复用同一组 L1 槽 |

arch22 内核按 query 和 KV tile 顺序递增 `taskId`，同一 lane 的 mm1/mm2 用 `taskId % 2` 选择 ping/pong 槽。DSL 的固定槽 pipe 以该遍历顺序生成 token，并按 token 升序复用各自的槽。

BMM1 L0C 只分配 BLOCK_M×baseN，逐块 Fixpipe 后复用；不再将 BLOCK_M×1024 全分配到 L0C。LoadData 按 16×16/512B fractal 块计搬运，并建立真实 RAW/WAR 关系。条件 push/pop 在规划时只扫描实际分支。

## FlashV2 API 语义

第一块：m=max(S)，p=exp(S-m)，l=sum(p)。更新块：m'=max(m,max(S))，alpha=exp(m-m')，p=exp(S-m')，l'=alpha*l+sum(p)。FlashV2 返回未归一化 p、l、m，更新时还返回 alpha；除法属于最终 Vec2。

实现按 CANN basic/generic 分支展开 Reduce、Brcb、Sub、Exp、Mul、Add、Copy、mask 和 PIPE_V。支持 FP32 ND、默认 [M,8] statistics、对齐 K≤1024；basic 要求 M%8=0/K%64=0。K=1024 basic 固定 splitM=8。`shape_info` 与物理形状不一致、statistics 宽度 1、NZ/outReduceMax 都显式拒绝。

API 校准配置仅落在 910B1。其他 A2/A3 设备使用其已有配置/明确的旧 profile alias，不代表取得同等精度。

## 当前实际分发路径

旧快照 `trace_after.json` 中 `T.copy` 生成 COPY；ASCEND_C_API 没有 COPY handler，允许 DEFAULT 回退的配置使它走 plain COPY。该问题已修正：FA 全部搬运显式写为 `T.compute.data_copy/data_copy_pad/fixpipe/load_data`，`dst=` 保留目标切片和管道 workspace 依赖，动态尺寸/stride 在事件绑定时求值。`fallback_suite=None` 使缺失模型直接报错。

当前 full 用例有 10368 次 DataCopy、128 次 DataCopyPad、1152 次 Fixpipe、3200 次 LoadData，全部 `used_suite=ascend_c_api, fallback=false`，通用 COPY 为零。GM→L1 为 ND2NZ，Fixpipe 为 ROW_MAJOR，输出 DataCopyPad 保留 BSND/BNSD 行间距及超 uint16 stride 的逐行路径。trace 保留指令参数、路径字节数和 `bandwidth_only` 状态。

DataCopy/Fixpipe API 有 CCE 展开，但搬运叶子依然复用带宽后端；Fixpipe 配置/FB staging 缺少曲线而计为零。本次没有调整带宽/时序系数：六组 GM/MTE1/Fixpipe 字节数及累计预测时间不变，MAPE 17.6726%→17.6664%，变化来自 UB copy。已完成的独立校准范围仍是 FlashV2、Cast、非 transpose LoadData2D；GM/Fixpipe 的探索测量没有形成新的通用校准参数。

## 保留的近似

1. K/V 的 L1 引用表示逻辑 KV tile，尚未还原 Matmul API 每个物理 L1 小块的双缓冲生命周期；不能据此证明完整 L1/UB 容量占用合法。
   配对广播与单 query 队列各自回收其逻辑 tile。混合两种路径时，跨 pipe 的物理 L1 槽覆盖次序尚未验证。
2. source Matmul Iterate/GetC 的请求队列、fake pair、标量控制、SetFlag/WaitFlag completion、preload 与 pipeline drain 未逐指令建模。当前 task 边界与整 tile token 会限制部分真实重叠。
3. BMM2 baseK=128 是现有诊断默认值；完整 Matmul host tiling 未解码。MMAD 次数/主要 bytes 在两个 profiler 锚点得到交叉核对，不能外推为所有形状都已核对。
4. GM/L2/NoC 带宽、Fixpipe 的启动与并发 completion 缺少独立、可推广的多核校准。保留已测原始数据，不用算子误差补偿系数修改它们。
5. Vec1/Vec2 的部分 UB SSA writeback 和 broadcast 仍是保守表达；stride、内存 bank 与 scratch 生命周期不完全等价于源码。
6. Cast 的曲线测的是串行 completion；当前配置接口仍将该曲线用于 issue/completion。未声称识别独立发射吞吐率。

在支持的 arch22 ND 分支，QK 与 P 共用同一 CV、lane 和 ping/pong 槽。每槽按 128 个 FP32 元素对齐，P 视图使用当前 tile 的有效行数和列数。下轮 BMM1 首次覆盖同槽前等待上一轮 BMM2 最后一次读 P，该依赖在关闭 L2 时同样生效。
