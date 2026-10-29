---
name: tilelang-accuracy-validation
description: Validate TileSim engineering models for tilelang kernels against CAModel/msprof op-simulator traces on 910B1. Use when collecting CANN Lab msprof traces for tilelang reference kernels, running batch TileSim cases, comparing instruction count/data volume/topology/latency across L0-L6 dimensions, and updating VALIDATION_INDEX.csv for GEMM/Vector/Complex operator families.
---

# Tilelang 精度验证 Skill

本 skill 用于 **TileSim 工程建模算子** 与 **tilelang 参考实现** 的 CANN Lab msprof op simulator 精度校验，覆盖 GEMM / Vector / Complex 三类算子族。

目标：按固定顺序定位 case 一致性 → 拓扑 → 指令数量 → 数据量 → 依赖 → 时间，最终输出 `VALIDATION_INDEX.csv` 汇总表。

## 适用场景

- 在 CANN Lab（910B1 simulator）上采集 tilelang kernel 的 CAModel trace
- 在本地运行 TileSim 生成 machine_trace.json
- 批量 L0-L6 对比并自动分类结论
- 为新模型（如 GLM-5.1）初始化精度验证目录结构

## 标准目录结构

```text
output/accuracy/<model>_validation/
  batch_cases.py                      # case 定义 (GEMM + Vector + Complex)
  run_batch_tilesim.py                # TileSim 批量运行脚本
  run_batch_compare.py                # L0-L6 对比脚本
  VALIDATION_INDEX.csv                # 汇总表 (最终交付)
  SUMMARY.md                          # 人类可读总结
  batch_tilesim_summary_*.json        # TileSim 运行摘要
  batch_compare_results_*.json        # 对比结果 JSON
  camodel/
    batch_msprof/<NODE>/              # GEMM 算子 CAModel 数据
    batch_vector_msprof/<NODE>/       # Vector 算子 CAModel 数据
    batch_complex_msprof/<NODE>/      # Complex 算子 CAModel 数据
    tilelang_<type>_batch.py          # CANN Lab 上的 tilelang 参数化采集脚本
    run_<type>_msprof.sh              # msprof 批量采集 shell 脚本
  <family>/<node>/tilesim/            # TileSim 输出
    machine_trace.json
    chrome_trace.json
    summary.json
```

## 标准流程

### 阶段一：Case 定义 (batch_cases.py)

每个 case 是一个 dict，必须包含：

```python
{
    "node": "Q_A_GEMM",              # 节点名 (大写 + 下划线)
    "op_cls": "EngGemmLinear",       # TileSim EngineeringOperator 类名
    "family": "gemm_linear",         # 算子族 (用于目录和 camodel_subdir 路由)
    "case_id": "GLM51_ATTN_PREFILL_128",  # 所属测试 case ID
    "input_dict": {                  # TileSim op_input.input_dict
        "m": 128, "k": 6144, "n": 2048,
        "dtype": "FP16", "acc_dtype": "FP32",
        "block_m": 128, "block_n": 256, "block_k": 64,
    },
    "tilelang": {                    # 对应 tilelang 脚本的参数
        "M": 128, "N": 2048, "K": 6144,
        "block_M": 128, "block_N": 256, "K_L1": 64,
    },
}
```

**三类 case 分组**：

| 类型 | 算子族示例 | 说明 |
|---|---|---|
| GEMM | gemm_linear | 纯 MMAD 算子，L3 检查 mmad 指令数 |
| Vector | rms_norm, rope, sigmoid, swiglu, elem_add | AIV 为主的向量算子，L3 检查 copy + vector ops |
| Complex | lightning_indexer, sparse_mla, topk_selector, grouped_gemm, moe_permute, moe_unpermute | AIC+AIV 混合算子，需特殊处理 |

**Shape 降级规则**（TileSim lowerer 限制）：

| 算子 | 原始 shape | 降级 shape | 原因 |
|---|---|---|---|
| ROPE_64 | M=4096, rope_dim=128 | M=1024, rope_dim=64 | pair 循环展开过多导致 lowerer 挂起 |
| SPARSE_MLA | topk=128, s_kv=128 | topk=32, s_kv=64 | lowerer 挂起 |
| GROUPED_GEMM | batch_sum_padded=1024, K=6144 | batch_sum_padded=128, K=512 | lowerer 挂起 |
| MOE_PERMUTE | hidden=6144 | hidden=512 | 嵌套 serial 循环导致 lowerer 挂起 |

### 阶段二：TileSim 运行 (run_batch_tilesim.py)

```bash
# 全部运行
python output/accuracy/<model>_validation/run_batch_tilesim.py

# 按 filter 运行
python output/accuracy/<model>_validation/run_batch_tilesim.py --filter gemm
python output/accuracy/<model>_validation/run_batch_tilesim.py --filter vector
python output/accuracy/<model>_validation/run_batch_tilesim.py --filter complex

# 指定单个 node
python output/accuracy/<model>_validation/run_batch_tilesim.py --node ATTN_RMS_NORM
```

**输出**：`<family>/<node>/tilesim/` 下的 `machine_trace.json` + `chrome_trace.json` + `summary.json`

**summary.json 关键字段**：
```json
{
  "node": "Q_A_GEMM",
  "case_id": "GLM51_ATTN_PREFILL_128",
  "family": "gemm_linear",
  "latency_us": 76.60,
  "event_count": 336,
  "op_counts": {"barrier": 136, "copy": 136, "gemm": 64},
  "resource_counts": {"aicore_0": 336},
  "data_transfer_bytes": {"GM_2_L1": 50331648, "L1_2_L0A": 16777216, "L0C_2_GM": 1048576},
  "tilesim_dir": "output/accuracy/glm51_validation/gemm_linear/q_a_gemm/tilesim"
}
```

**常见问题**：
- lowerer 挂起：降级 shape（参考 Shape 降级规则）
- summary.json 缺失：从 machine_trace.json 提取 events 统计数据补生成
- OOM：减小 block_M / block_N

### 阶段三：CANN Lab tilelang 采集

#### 3.1 环境准备

CANN Lab 连接（通过 VSCode Huawei Developer Space 插件 + SSH tunnel）：

```bash
# SSH config: ~/.devenv/.ssh/config
# Host alias 随实例重启变化，需用户在 VSCode 重连
ssh -F ~/.devenv/.ssh/config <HOST_ALIAS> "<cmd>"
```

**CANN Lab 环境（每次执行前必须 source）**：
```bash
export CANN_HOME=${CANN_HOME:-<remote_cann_root>}
export TILELANG_ASCEND_ROOT=${TILELANG_ASCEND_ROOT:-<remote_tilelang_ascend_root>}
export PYTHON_ENV_BIN=${PYTHON_ENV_BIN:-<remote_python_env_bin>}
source "$CANN_HOME/set_env.sh"
export PATH="$PYTHON_ENV_BIN:$PATH"
export PYTHONPATH="$TILELANG_ASCEND_ROOT"
export LD_LIBRARY_PATH="$CANN_HOME/aarch64-linux/simulator/dav_2201/lib:$CANN_HOME/tools/ptoas/lib:$LD_LIBRARY_PATH"
```

**关键路径**：
- CANN: `$CANN_HOME`
- tilelang-ascend 源码: `$TILELANG_ASCEND_ROOT`
- tilelang 参考实现: `$TILELANG_ASCEND_ROOT/examples/<op>/`
- simulator lib: `$CANN_HOME/aarch64-linux/simulator/dav_2201/lib`

#### 3.2 tilelang 参数化采集脚本

创建 `tilelang_<type>_batch.py`，为每类算子实现参数化的 tilelang kernel：

```python
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[1], pass_configs=pass_configs)
def _rope(M, hidden_size, rope_dim, block_M):
    # ... tilelang kernel 实现
    pass

def run_rope(node, M, hidden_size, rope_dim, block_M):
    func = _rope(M, hidden_size, rope_dim, block_M)
    # 构造输入、运行、验证
    # ...

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", choices=["rope", "rms_norm", ...])
    parser.add_argument("--node", required=True)
    # 各算子参数
    args = parser.parse_args()
    # 路由到对应 run_* 函数
```

**参考实现对齐**：必须读取 `$TILELANG_ASCEND_ROOT/examples/<op>/` 下的官方示例，确保参数和实现一致。

#### 3.3 msprof 批量采集脚本

```bash
#!/bin/bash
# run_<type>_msprof.sh
export CANN_HOME=${CANN_HOME:-<remote_cann_root>}
export TILELANG_ASCEND_ROOT=${TILELANG_ASCEND_ROOT:-<remote_tilelang_ascend_root>}
export PYTHON_ENV_BIN=${PYTHON_ENV_BIN:-<remote_python_env_bin>}
source "$CANN_HOME/set_env.sh"
export PATH="$PYTHON_ENV_BIN:$PATH"
export PYTHONPATH="$TILELANG_ASCEND_ROOT"
export LD_LIBRARY_PATH="$CANN_HOME/aarch64-linux/simulator/dav_2201/lib:$CANN_HOME/tools/ptoas/lib:$LD_LIBRARY_PATH"

SCRIPT=/tmp/tilelang_<type>_batch.py
SOC=Ascend910B1
OUTPUT_BASE=/tmp/<type>_msprof
TIMEOUT=600

run_msprof() {
    local NODE=$1
    local OP=$2
    shift 2
    local PARAMS="$@"
    echo "[$NODE] msprof (op=$OP, params=$PARAMS)..."
    timeout $TIMEOUT msprof op simulator \
        --output=$OUTPUT_BASE/$NODE \
        --soc-version=$SOC \
        --application="python $SCRIPT --op $OP --node $NODE $PARAMS" 2>&1 | tail -15
    local RC=$?
    # 处理返回码: 0=成功, 124=超时, 其他=失败
}

run_msprof NODE_1 op1 --param1 val1
run_msprof NODE_2 op2 --param1 val1
# ...
```

**msprof 命令关键点**：
- 必须使用 `--output=<path>` 和 `--application="<cmd>"` 语法（`=` 赋值）
- 必须设置 `--soc-version=Ascend910B1`
- 必须添加 simulator lib 路径到 LD_LIBRARY_PATH
- 用 `timeout` 防止单个算子卡死
- 不要用 `set -e`，允许单个算子失败继续

#### 3.4 CAModel 输出结构

msprof op simulator 输出两种结构：

**结构 A（完整后处理）**：
```text
<NODE>/OPPROF_<timestamp>_<id>/
  dump/
    aicore_binary.o
    stars_log0.dump
  simulator/
    visualize_data.bin       # Chrome Trace Event JSON (二进制 padding)
    trace.json               # 合并的 trace
    core0.cubecore0/
      core0.cubecore0_code_exe.csv
      core0.cubecore0_instr_exe.csv
      trace.json
    core0.veccore0/
      ...
    core0.veccore1/
      ...
```

**结构 B（仅原始 dump，无后处理）**：
```text
<NODE>/OPPROF_<timestamp>_<id>/
  device0/
    kernel_kernel/0/dump/
      aicore_binary.o
      stars_log0.dump
    tmp_dump/
      profile_task_log0.toml    # 含 task duration (cycles) + block 信息
      profile_aic_log0.toml
      profile_aiv_log0.toml
      core0_summary_log
      core0_wave.vcd
```

**数据源回退链**（优先级从高到低）：
1. `OpBasicInfo*.csv` → `Task Duration(us)` + `Block Dim`
2. `profile_task_log0.toml` → `duration` (cycles) / 1650 MHz = us
3. `stars_log0.dump` → `[context_start]` 到 `[context_end]` 的 tick 范围 + `blkdim`

#### 3.5 下载 CAModel 数据

```bash
# 在本地 camodel/ 目录下创建子目录
mkdir -p output/accuracy/<model>_validation/camodel/batch_<type>_msprof/<NODE>

# scp 下载
scp -r -F ~/.devenv/.ssh/config \
    "<HOST_ALIAS>:/tmp/<type>_msprof/<NODE>/*" \
    output/accuracy/<model>_validation/camodel/batch_<type>_msprof/<NODE>/
```

**CANN Lab 网速约 2 MB/s**，单算子数据约 1-10 MB，可批量下载。

### 阶段四：L0-L6 对比 (run_batch_compare.py)

```bash
# 全部对比
python output/accuracy/<model>_validation/run_batch_compare.py

# 按 filter 对比
python output/accuracy/<model>_validation/run_batch_compare.py --filter gemm
python output/accuracy/<model>_validation/run_batch_compare.py --filter vector
python output/accuracy/<model>_validation/run_batch_compare.py --filter complex
```

#### L0-L6 维度定义

| Level | 名称 | 检查内容 | 通过条件 |
|---|---|---|---|
| L0 | Case 一致性 | dtype / shape / 参数对齐 | input_dict 与 tilelang 参数匹配 |
| L1 | Tiling 一致性 | tiling mode / block shape / useCoreNum 等参数 | TileSim 动态 tiling 符号与 tilelang/CAModel tiling 匹配 |
| L2 | 拓扑 | block_dim / CV group 数量 | cm_block_dim == exp_blocks (或 *2, 或 0) |
| L3 | 指令数量 | op_counts 按算子类型检查 | GEMM: mmad; Vector: copy + vec ops; Complex: 按算子 |
| L4 | 数据量 | data_transfer_bytes 按路径检查 | GM_2_L1, L0C_2_GM, GM_2_UB, UB_2_GM |
| L5 | 依赖 | TileSim local DAG | events 中存在 predecessors |
| L6 | 时间 | latency ratio | cm_duration / ts_latency |

#### Analytical Stats（期望值计算）

**GEMM** (`analytical_gemm_stats`)：
```python
m_num = M // block_M
n_num = N // block_N
k_num = K // block_K
total_blocks = m_num * n_num
MMAD_total = k_num * total_blocks
GM_to_L1 = (block_M * block_K + block_K * block_N) * 2 * k_num * total_blocks  # fp16
L0C_to_GM = block_M * block_N * 2 * total_blocks
```

**Vector** (`analytical_vector_stats`)：按 op 类型（rms_norm / sigmoid / swiglu / elem_add / rope）计算期望 blocks、GM↔UB bytes。

**Complex** (`analytical_complex_stats`)：按 op 类型（rope / topk_selector / grouped_gemm / lightning_indexer / sparse_flash_attn / moe_permute / moe_unpermute）计算。

#### 路由逻辑

```python
def _is_complex_case(case):
    complex_nodes = {c["node"] for c in ALL_COMPLEX_CASES}
    if case["node"] in complex_nodes:
        return True
    # 也检查 family 和 tilelang.op
    complex_ops = {"grouped_gemm", "lightning_indexer", ...}
    complex_families = {"lightning_indexer", "sparse_mla", ...}
    return case.get("family") in complex_families or tl.get("op") in complex_ops
```

**路由优先级**：complex > vector > gemm（因为 rope 同时出现在 Vector 和 Complex 中）

#### 结论分类

| conclusion | 条件 |
|---|---|
| `accept_with_known_gap` | L0 pass, L2 pass, L3 matched, ratio < 3x 或 cm=0 |
| `accept_with_time_gap` | L0 pass, L2 pass, L3 matched, ratio >= 3x |
| `approximation` | 近似建模算子（topk_selector, moe_permute, moe_unpermute） |
| `approximation_no_camodel` | 近似算子 + CAModel 数据缺失 |
| `fix_required` | L0 fail 或 L3 不匹配 或 CAModel 缺失（非近似算子） |
| `case_mismatch` | L0 fail |

### 阶段五：更新 VALIDATION_INDEX.csv

CSV 格式（14 列）：
```csv
case,family,node,L0,L1,L2,L3,L4,L5,L6_ratio,conclusion,tilesim_latency_us,camodel_latency_us,artifact_dir
```

**追加规则**：
- 检查 node 是否已存在，避免重复
- L3/L4 字段中的逗号替换为分号
- latency 保留 2 位小数
- artifact_dir 指向 `<family>/<node>` 目录

## CANN Lab 采集常见问题

| 问题 | 原因 | 解决方案 |
|---|---|---|
| `argument --output miss value` | 使用了空格分隔语法 | 改用 `--output=<path>` 和 `--application="<cmd>"` |
| `Failed to load simulator so` | LD_LIBRARY_PATH 缺失 | 添加 simulator lib 路径 |
| `AclOpKernelInit failed` | kernel 编译失败或参数不合法 | 检查 shape 参数是否为 2 的幂 |
| msprof 无 visualize_data.bin | AICMIX kernel 后处理限制 | 使用 profile_task_log0.toml 或 stars_log0.dump 回退 |
| `blkdim=0` | stars_log 解析问题 | 从 `[block_start]` 行提取 `blkdim=` |
| bisheng 编译卡住 | tilelang kernel 复杂 | 用 `timeout` 限制，降级 shape |
| `buffer region IndexError` | tilelang 参考实现 bug | 跳过该算子，标记 `camodel_missing` |

## TileSim Lowerer 限制

| 算子类型 | 限制 | 降级策略 |
|---|---|---|
| ROPE (pair 循环) | rope_dim > 64 或 M > 1024 时挂起 | 降级 rope_dim=64, M=1024 |
| SPARSE_MLA | topk * s_kv 过大时挂起 | 降级 topk=32, s_kv=64 |
| GROUPED_GEMM | batch_sum_padded * K 过大时挂起 | 降级 batch_sum_padded=128, K=512 |
| MOE_PERMUTE | hidden > 512 时嵌套循环挂起 | 降级 hidden=512 |

**降级后必须同步更新 batch_cases.py 中的 input_dict 和 tilelang 参数。**

## 验证命令

```bash
# 运行 TileSim
python output/accuracy/<model>_validation/run_batch_tilesim.py --filter complex

# 运行 L0-L6 对比
python output/accuracy/<model>_validation/run_batch_compare.py --filter complex

# 验证 CSV 行数
wc -l output/accuracy/<model>_validation/VALIDATION_INDEX.csv

# 检查结论分布
cut -d',' -f11 output/accuracy/<model>_validation/VALIDATION_INDEX.csv | sort | uniq -c
```

## 交付标准

完成一个模型的精度验证时，必须给出：

1. `VALIDATION_INDEX.csv`：包含所有 case 的 L0-L6 结论
2. `SUMMARY.md`：人类可读的总结报告
3. `batch_tilesim_summary_*.json`：TileSim 运行摘要
4. `batch_compare_results_*.json`：对比结果 JSON
5. `camodel/batch_*_msprof/<NODE>/`：CAModel 原始数据
6. `<family>/<node>/tilesim/`：TileSim trace 数据

**结论统计示例**：
```text
33 cases total
  accept_with_known_gap: 18
  accept_with_time_gap: 7
  approximation: 1
  approximation_no_camodel: 2
  fix_required: 5
```

## 参考文件

- msprof op simulator skill：优先使用当前环境提供的 `msprof-op-simulator` skill；如果没有该 skill，请按项目约定的 CAModel/msprof 流程执行。
- TileSim 工程算子：`ops/eng/<op_name>/<common|a2a3|a2a3_ascend_c|a5>/` 下的 `operator.py` 与 `dsl.py`。单实现注册在实现类上，多实现额外在算子根目录的 `operator.py` 注册分发类。
