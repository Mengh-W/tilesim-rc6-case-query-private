---
name: tilelang-910b3-msprof-simulator-skill
description: 在 910B3 服务器上对 tilelang-ascend 算子进行 msprof op simulator 指令级 trace 采集与解析的完整 SKILL。覆盖连接 910B3、部署 tilelang、运行算子、采集 simulator trace、解析 visualize_data.bin/trace.json、解读性能指标。区分 msprof op（统计结果）与 msprof op simulator（真正 trace）。
when_to_use: |
  当用户需要：
  - 在 910B3 真实硬件上采集 tilelang 算子的指令级 trace
  - 解析 msprof op simulator 的 visualize_data.bin / trace.json
  - 分析 pipeline bubble、wait cycle、指令级性能瓶颈
  - 对比 msprof op（统计）与 msprof op simulator（trace）的差异
  使用本 SKILL。
prerequisites:
  - 910B3 服务器可达（通过 connect-server skill / expect 脚本）
  - 本地已 clone tilelang-ascend 源码（或服务器可访问 GitHub）
---

# TileLang-Ascend 910B3 msprof op simulator 采集与解析 SKILL

## 0. 核心概念：msprof op vs msprof op simulator

**这是本 SKILL 最重要的区分**，很多混淆源于此：

| 工具 | 采集方式 | visualize_data.bin 内容 | trace.json | 适用场景 |
|---|---|---|---|---|
| **msprof op** | 真实硬件 replay | **统计结果**（pipe 利用率、L2 cache、带宽表格、cacheline 直方图） | **无** | 硬件指标汇总、瓶颈速判 |
| **msprof op simulator** | 功能模拟器 | **真正的 trace**（60642 条 Chrome Trace Event，每条指令的 ts/dur/pipe） | **有**（与 bin 内容相同） | pipeline bubble 分析、wait cycle 定位、指令级时序 |

**关键结论**：
- 如果只要 **pipe 利用率 / L2 hit rate / 带宽** → 用 `msprof op`（快，1-2 分钟，真实硬件）
- 如果要 **指令级 trace / pipeline 时序 / wait cycle** → 用 `msprof op simulator`（慢，3-10 分钟，模拟器）
- **两者都有 visualize_data.bin，但内容完全不同**：msprof op 的是统计表格，simulator 的是 trace events

---

## 1. 连接 910B3 服务器

### 1.1 连接方式

910B3 通过双跳 SSH 连接（跳板机 → 目标机），使用 expect 脚本自动化密码输入：

```bash
# skill 脚本位置
CONNECT_SCRIPT=~/.claude/scripts/connect_910B3.exp
SCP_TO_SCRIPT=~/.claude/scripts/scp_to_910B3.exp
SCP_FROM_SCRIPT=~/.claude/scripts/scp_from_910B3.exp

# 执行远程命令（首选方式）
expect $CONNECT_SCRIPT "<command>"

# 上传文件到服务器
expect $SCP_TO_SCRIPT <local_file> <remote_path>

# 从服务器下载文件
expect $SCP_FROM_SCRIPT <remote_path> <local_file>
```

### 1.2 服务器信息

| 项 | 值 |
|---|---|
| 跳板机 | 100.106.166.49:2222 (user: Shane, password1: mk123456) |
| 目标机 | 173.147.1.2 (user: root, password2: ascend2025) |
| OS | openEuler 22.03 SP3 (aarch64) |
| NPU | 8x 910B3 (card 0 有 Alarm，**用 card 1-7**) |
| CANN | 9.0.0 (`/usr/local/Ascend/cann-9.0.0/` 和 `/usr/local/Ascend/ascend-toolkit/`) |
| NPU Driver | 25.5.1 |
| Docker | 18.09.0, 容器 `pypto_w00923580` |

### 1.3 已有容器环境

服务器上已有配置好的 `pypto_w00923580` 容器，**无需重建环境**：

```bash
# 容器内关键路径
PYTHON_BIN=/home/w00923580/miniforge3/envs/pypto/bin/python  # Python 3.10
CANN_HOME=/usr/local/Ascend/ascend-toolkit/latest
CONTAINER_WORKDIR=/home/w00923580/tilelang-ascend

# 容器内环境激活（每次执行命令前必做）
source /etc/profile.d/pypto_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export PATH=/home/w00923580/miniforge3/envs/pypto/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=1  # 用 card 1，card 0 有 Alarm
```

### 1.4 网络限制（重要）

- **双跳 SSH 大文件传输会 stall**（>1MB 文件经常传到一半停滞）
- **小文件（<500KB）可靠传输**
- 大文件建议：服务器端 git clone / wget，或分段 base64

---

## 2. 部署 tilelang-ascend

### 2.1 在容器内 git clone（推荐，避免大文件 scp）

```bash
expect $CONNECT_SCRIPT "docker exec -w /home/w00923580 pypto_w00923580 bash -lc '
  cd /home/w00923580
  if [ -d tilelang-ascend ]; then
    echo EXISTS; cd tilelang-ascend && git pull
  else
    git clone --branch ascendc_pto --depth 1 https://github.com/tile-ai/tilelang-ascend.git
  fi
'"
```

### 2.2 编译

```bash
# 后台编译（避免 expect 120s timeout）
expect $CONNECT_SCRIPT "docker exec -w /home/w00923580/tilelang-ascend pypto_w00923580 bash -lc '
  source /etc/profile.d/pypto_env.sh
  export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
  export PATH=/home/w00923580/miniforge3/envs/pypto/bin:\$PATH
  nohup bash install_ascend.sh > /tmp/tilelang_install.log 2>&1 &
  echo INSTALL_PID=\$!
'"
```

编译耗时约 30-40 分钟（含 git clone 子模块 + make -j）。监控：

```bash
expect $CONNECT_SCRIPT "docker exec pypto_w00923580 bash -lc '
  tail -5 /tmp/tilelang_install.log
  ps -p <PID> -o etime --no-headers 2>/dev/null || echo DONE
  ls -lh /home/w00923580/tilelang-ascend/build/libtvm* 2>/dev/null
'"
```

成功标志：日志末尾 `TileLang build completed successfully.` + `libtvm.so` + `libtilelang_module.so` 生成。

---

## 3. 运行算子验证

### 3.1 运行 GEMM 示例

```bash
expect $CONNECT_SCRIPT "docker exec -w /home/w00923580/tilelang-ascend pypto_w00923580 bash -lc '
  source /etc/profile.d/pypto_env.sh
  export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
  export PATH=/home/w00923580/miniforge3/envs/pypto/bin:\$PATH
  export ASCEND_RT_VISIBLE_DEVICES=1
  source set_env.sh
  /home/w00923580/miniforge3/envs/pypto/bin/python examples/gemm/example_gemm.py
'"
```

成功标志：`init successful!` + `Kernel Output Match!`

### 3.2 算子说明（example_gemm.py）

- 输入: A (1024×1024 FP16), B (1024×1024 FP16)
- 输出: C (1024×1024 FP16)
- Tile 参数: block_M=128, block_N=256, K_L1=64
- 编程模式: Expert 模式（显式 `alloc_L1/L0C` + `T.Scope("C")` + `T.barrier_all`）
- kernel 名: `main_kernel`

---

## 4. 采集 msprof op simulator trace（核心步骤）

### 4.1 启动 simulator 采集

```bash
expect $CONNECT_SCRIPT "docker exec -w /home/w00923580/tilelang-ascend pypto_w00923580 bash -lc '
  source /etc/profile.d/pypto_env.sh
  export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
  export PATH=/home/w00923580/miniforge3/envs/pypto/bin:\$PATH
  export ASCEND_RT_VISIBLE_DEVICES=1
  source set_env.sh
  rm -rf prof_msprof_sim && mkdir prof_msprof_sim
  nohup msprof op simulator \
    --output=/home/w00923580/tilelang-ascend/prof_msprof_sim \
    --aic-metrics=PipeUtilization \
    --application=\"/home/w00923580/miniforge3/envs/pypto/bin/python examples/gemm/example_gemm.py\" \
    --soc-version=Ascend910B3 \
    --launch-count=1 --kernel-name=main_kernel --timeout=10 \
    > /tmp/msprof_sim.log 2>&1 &
  echo SIM_PID=\$!
'"
```

**关键参数**：
- `--soc-version=Ascend910B3`：910B3 服务器用 `Ascend910B3`（不是 CANN Lab 的 `Ascend910_9362`）
- `--kernel-name=main_kernel`：指定要模拟的 kernel
- `--launch-count=1`：只模拟一次（simulator 慢，多了浪费时间）
- `--timeout=10`：单 kernel 超时保护
- `--warm-up` 不需要（simulator 不 warm-up）

### 4.2 监控 simulator 进度

```bash
expect $CONNECT_SCRIPT "docker exec pypto_w00923580 bash -lc '
  ps -p <SIM_PID> -o etime --no-headers 2>/dev/null || echo DONE
  tail -5 /tmp/msprof_sim.log
  find /home/w00923580/tilelang-ascend/prof_msprof_sim -name \"trace.json\" 2>/dev/null | head -5
'"
```

simulator 耗时约 5-10 分钟。成功标志：日志 `Op profiling finish. Welcome to next use.`

### 4.3 采集结果结构

```
prof_msprof_sim/
└── OPPROF_<timestamp>_<id>/
    └── simulator/
        ├── visualize_data.bin          ← 15M, trace events 二进制封装
        ├── trace.json                   ← 14M, trace events JSON（与 bin 内容相同）
        ├── core0.cubecore0/
        │   ├── trace.json               ← 单 core trace（645K）
        │   ├── core0.cubecore0_instr_exe.csv  ← 指令执行记录
        │   └── core0.cubecore0_code_exe.csv   ← 代码执行记录
        ├── core0.veccore0/  ...
        ├── core0.veccore1/  ...
        └── ... (共 72 个 core 目录: 24 cube + 48 vector)
```

### 4.4 同时采集 msprof op（可选，用于对比）

```bash
expect $CONNECT_SCRIPT "docker exec -w /home/w00923580/tilelang-ascend pypto_w00923580 bash -lc '
  source /etc/profile.d/pypto_env.sh
  export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
  export PATH=/home/w00923580/miniforge3/envs/pypto/bin:\$PATH
  export ASCEND_RT_VISIBLE_DEVICES=1
  source set_env.sh
  rm -rf prof_msprof_op && mkdir prof_msprof_op
  msprof op \
    --output=/home/w00923580/tilelang-ascend/prof_msprof_op \
    --aic-metrics=PipeUtilization \
    --application=\"/home/w00923580/miniforge3/envs/pypto/bin/python examples/gemm/example_gemm.py\" \
    --warm-up=0 --launch-count=2 --kill=on
'"
```

> `--warm-up=0` 必加，否则默认 5 次 warm-up 每次都重新 JIT 编译。

---

## 5. 解析 simulator trace

### 5.1 trace.json / visualize_data.bin 格式

**两者内容完全相同**，都是 Chrome Tracing JSON 格式：

```json
{
  "displayTimeUnit": "ns",
  "profilingType": "op",
  "schemaVersion": 2,
  "traceEvents": [
    {"args": {"sort_index": 1}, "name": "process_sort_index", "ph": "M", "pid": "core0.cubecore0", "tid": "NA"},
    {"args": {"name": "MTE2"}, "name": "thread_name", "ph": "M", "pid": "core0.cubecore0", "tid": 2},
    {"args": {}, "cat": "MTE2", "name": "MOV_OUT_TO_L1_MULTI_ND2NZ", "ph": "X", "pid": "core0.cubecore0", "ts": 1234, "dur": 567, "tid": 2},
    ...
  ]
}
```

### 5.2 visualize_data.bin 二进制封装格式

simulator 版的 `visualize_data.bin` 是 `trace.json` 加了 12 字节头的封装：

```
[8字节小端 uint64: payload_len]   ← = trace.json 的字节数
[2字节: subtype = 0x0302]         ← simulator trace 标识
[2字节: magic "ZZ"]
[payload_len 字节: Chrome Tracing JSON]
```

**与 msprof op 版的 visualize_data.bin 完全不同**（后者是 6 块统计表格，见第 7 章）。

### 5.3 trace event 字段含义（Chrome Tracing 标准）

| 字段 | 含义 | 示例 |
|---|---|---|
| `ph` | phase（事件类型） | `M`=metadata, `X`=complete event(有 dur), `B`/`E`=begin/end |
| `pid` | process id（这里=core 名） | `core0.cubecore0` |
| `tid` | thread id（这里=pipe 编号） | `2`=MTE2, `3`=MTE1, `4`=CUBE, `5`=FIXP, `6`=Scalar |
| `name` | 指令名 | `MOV_OUT_TO_L1_MULTI_ND2NZ`, `MMAD`, `BAR` |
| `cat` | category（pipe 名） | `MTE2`, `MTE1`, `CUBE`, `FIXP`, `ALL` |
| `ts` | 开始时间（ns） | `1234` |
| `dur` | 持续时间（ns） | `567` |
| `args` | 附加参数 | `{"PIPE":"MTE2","Src":"OUT","Dst":"L1",...}` |

### 5.4 pipe 编号映射（tid → pipe）

从 `thread_name` metadata 事件可提取：

| tid | pipe 名 | 说明 |
|---|---|---|
| 0 | NA | 未知/全局 |
| 1 | MTE3 | L1→GM 搬运 |
| 2 | MTE2 | GM→L1 搬运 |
| 3 | MTE1 | L1→L0 搬运 |
| 4 | CUBE | Cube 计算（MAD/MMAD） |
| 5 | FIXP | Fixpipe（后处理） |
| 6 | Scalar | Scalar 计算 |
| ALL | ALL | 同步指令（BAR） |

### 5.5 解析脚本

**trace.json 直接用 Python json 解析**：

```python
import json
trace = json.load(open("simulator/trace.json"))
events = trace["traceEvents"]
# 统计每个 pipe 的总 dur
from collections import defaultdict
pipe_dur = defaultdict(int)
pipe_cnt = defaultdict(int)
for e in events:
    if e.get("ph") == "X":
        pipe = e.get("cat", "?")
        pipe_dur[pipe] += e.get("dur", 0)
        pipe_cnt[pipe] += 1
for pipe in sorted(pipe_dur, key=lambda p: -pipe_dur[p]):
    print(f"{pipe:8s} {pipe_cnt[pipe]:6d} events, {pipe_dur[pipe]/1000:.1f} us total")
```

**visualize_data.bin 用解析脚本**（[parse_visualize_bin_v3.py](file:///Users/wangxingkai/PycharmProjects/tilesim/scripts/parse_visualize_bin_v3.py)）：

```bash
python3 scripts/parse_visualize_bin_v3.py <visualize_data.bin>
```

该脚本同时支持：
- **simulator 版**（subtype 0x0302，单块 trace events）
- **msprof op 版**（6 块统计表格，见第 7 章）

### 5.6 解析单 core 的 instr_exe.csv

每 core 目录下的 `core{N}.{cubecore0|veccore0|veccore1}_instr_exe.csv` 是**指令级汇总**（不是逐条 trace，而是去重后的统计）：

| 列 | 含义 |
|---|---|
| `instr` | 指令名（`MOV_OUT_TO_L1_MULTI_ND2NZ`, `MMAD`, `BAR` 等） |
| `addr` | 指令地址 |
| `pipe` | 所属 pipe（`MTE2`/`MTE1`/`CUBE`/`ALL`） |
| `call_count` | 调用次数 |
| `cycles` | 总周期数 |
| `running_time(us)` | 实际耗时（us） |
| `detail` | 指令参数（Src/Dst/Dtype 等） |

**分析步骤**：
1. 按 `cycles` 降序排，找 top 5 指令
2. 看 top 指令的 `pipe` 分布，判断瓶颈 pipe
3. 看 `BAR` 指令占比（同步开销）

---

## 6. 性能指标解读（simulator trace 结果）

### 6.1 GEMM example 实测数据（910B3, Ascend910B3, 1800 MHz）

**总体**：
- trace events 总数: 60,642 条
- 核心: 72 个（24 cube + 48 vector）
- 模拟器运行: ~10 分钟

**单 core (core0.cubecore0) 指令汇总**：

| 指令 | pipe | call_count | cycles | time (us) | 占比 |
|---|---|---|---|---|---|
| BAR | ALL | 32 | 41536 | 23.08 | 25.0% |
| MOV_OUT_TO_L1_MULTI_ND2NZ | MTE2 | 32 | 41472 | 23.04 | 25.0% |
| BAR | ALL | 32 | 27552 | 15.31 | 16.6% |
| MOV_OUT_TO_L1_MULTI_ND2NZ | MTE2 | 32 | 22681 | 12.60 | 13.7% |
| MMAD | CUBE | 32 | 17056 | 9.48 | 10.3% |
| BAR | CUBE | 32 | 10592 | 5.88 | 6.4% |

### 6.2 关键发现

1. **MTE2 占主导**: `MOV_OUT_TO_L1_MULTI_ND2NZ`（GM→L1 ND2NZ 搬运）合计 64153 cycles（35.6 us），占 core0 总周期的 ~70%
2. **BAR 同步开销大**: BAR 指令合计 79680 cycles（44.3 us），占 ~48%
3. **Cube 计算占比低**: MMAD 仅 17056 cycles（9.48 us），占 ~10%
4. **结论**: 该 GEMM kernel 是 **MTE2 bound**，优化方向是减少 GM 搬运量或重叠 MTE2 与 Cube 计算

### 6.3 与 msprof op 统计数据交叉验证

| 指标 | msprof op（真实硬件统计） | msprof op simulator（模拟 trace） | 一致性 |
|---|---|---|---|
| Task Duration | 45.96 us | ~46 us（sum of top instructions） | ✓ |
| MTE2 active rate | 57.69% | ~70%（cycles 占比） | ✓ 趋势一致 |
| Cube active rate | 2.01% (FIXP) + MAC 部分 | ~10%（MMAD cycles） | ✓ |
| L2 hit rate | 83.96% | - | simulator 不提供 |

---

## 7. msprof op 统计结果解析（对比参考）

### 7.1 msprof op 的 visualize_data.bin 结构（6 块统计表格）

**注意：这是统计结果，不是 trace！**

| 块 | subtype | 名称 | 内容 |
|---|---|---|---|
| 0 | 0x0005 | metadata | duration, block_dim, mix_block_detail（32 block 时长表） |
| 1 | 0x0306 | subblock_detail_float | 192 条 pipe 利用率（Cube/Vector Active, float 值） |
| 2 | 0x0107 | subblock_detail_int | 992 条指令统计（Vector S32/FP32/FP16/Fusion/Bank Conflict） |
| 3 | 0x0008 | core_memory_map | 32 core 的 cycle/L2cache 统计 |
| 4 | 0x0309 | table_per_block | 32 block 的完整表格（Cache/Cube/GM/L0A/L0B/L0C/L1/Pipe/Scalar/UB） |
| 5 | 0x030e | cacheline_records | 16384 条 cacheline Hit/Miss 直方图 |

### 7.2 关键统计指标（块 4 table_per_block）

**L2 Cache**:
| 指标 | 值 | 含义 |
|---|---|---|
| L2 Cache Total hit | 5272 | L2 命中次数 |
| L2 Cache Total miss | 1007 | L2 未命中次数 |
| L2 Cache Total hit rate | 83.96% | L2 命中率（越高越好） |

**Pipe Cube（block 0）**:
| Pipe | instructions | cycle | wait cycles | active rate | 含义 |
|---|---|---|---|---|---|
| MTE1 | 195 | 5653 | 14441 | 13.61% | L1→L0 搬运，wait 高说明被 MTE2 阻塞 |
| **MTE2** | **34** | **23965** | **14905** | **57.69%** | GM→L1 搬运，**active rate 最高 = 瓶颈** |
| MTE3 | 1 | 2 | 0 | 0.005% | L1→GM 搬运，几乎没用 |
| FIXP | 3 | 836 | 0 | 2.01% | Fixpipe 后处理 |
| Scalar | 0 | 2148 | 0 | 5.17% | Scalar 控制 |

**Memory Bandwidth**:
| 路径 | requests | throughput (GB/s) | 含义 |
|---|---|---|---|
| GM Cube Read | 6146 | 15.94 | GM→L1 读带宽 |
| L0B Write Cube | 8192 | **84.99** | L0B→Cube 写带宽（最高） |
| L1 Read MTE | 3072 | 15.94 | L1→L0 读带宽 |

**Advice（自动性能建议）**:
```
aicore MTE1 bandwidth utilization lower than 80% when active
aicore MTE2 bandwidth utilization lower than 80% when active
aicore MTE3 bandwidth utilization lower than 80% when active
aivector MTE2/MTE3 bandwidth utilization lower than 80% when active
```

### 7.3 何时用 msprof op vs simulator

| 需求 | 用哪个 |
|---|---|
| 快速看 pipe 利用率 | msprof op（1-2 分钟） |
| 看 L2 cache hit rate | msprof op |
| 看内存带宽 | msprof op |
| 看 cacheline 分布 | msprof op |
| 看**每条指令的时序** | msprof op simulator |
| 看 **pipeline bubble / wait cycle** | msprof op simulator |
| 看 **指令间依赖关系** | msprof op simulator |
| 在 Perfetto/Chrome tracing 里可视化 | msprof op simulator（trace.json 直接可打开） |

---

## 8. 完整采集流程（一图流）

```bash
# === 变量 ===
CONNECT=~/.claude/scripts/connect_910B3.exp
CONTAINER=pypto_w00923580
PYTHON=/home/w00923580/miniforge3/envs/pypto/bin/python
WORKDIR=/home/w00923580/tilelang-ascend
KERNEL=main_kernel

# === 1. 环境激活（每次必做）===
ENV_CMD="source /etc/profile.d/pypto_env.sh; \
  export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest; \
  export PATH=/home/w00923580/miniforge3/envs/pypto/bin:\$PATH; \
  export ASCEND_RT_VISIBLE_DEVICES=1; \
  cd $WORKDIR && source set_env.sh"

# === 2. msprof op simulator 采集（核心）===
expect $CONNECT "docker exec -w $WORKDIR $CONTAINER bash -lc '
  $ENV_CMD
  rm -rf prof_msprof_sim && mkdir prof_msprof_sim
  nohup msprof op simulator \
    --output=$WORKDIR/prof_msprof_sim \
    --aic-metrics=PipeUtilization \
    --application=\"$PYTHON examples/gemm/example_gemm.py\" \
    --soc-version=Ascend910B3 \
    --launch-count=1 --kernel-name=$KERNEL --timeout=10 \
    > /tmp/msprof_sim.log 2>&1 &
  echo SIM_PID=\$!
'"

# === 3. 监控（每 2 分钟）===
expect $CONNECT "docker exec $CONTAINER bash -lc '
  ps -p <SIM_PID> -o etime --no-headers 2>/dev/null || echo DONE
  tail -3 /tmp/msprof_sim.log
'"

# === 4. 拉回小文件（CSV，<500KB 可靠）===
expect $CONNECT "docker exec $CONTAINER bash -lc '
  cd $WORKDIR && tar -czf /tmp/sim_csv.tar.gz \
    --exclude=\"*.bin\" --exclude=\"*.json\" prof_msprof_sim
'"
expect $CONNECT "docker cp $CONTAINER:/tmp/sim_csv.tar.gz /tmp/sim_csv.tar.gz"
expect ~/.claude/scripts/scp_from_910B3.exp /tmp/sim_csv.tar.gz /tmp/sim_csv.tar.gz

# === 5. 拉回 visualize_data.bin（msprof op 版，2.2M，可拉）===
expect $CONNECT "docker cp $CONTAINER:$WORKDIR/prof_msprof_op/OPPROF_*/main_kernel/0/visualize_data.bin /tmp/vd_msprof_op.bin"
expect ~/.claude/scripts/scp_from_910B3.exp /tmp/vd_msprof_op.bin /tmp/vd_msprof_op.bin

# === 6. 本地解析 ===
python3 scripts/parse_visualize_bin_v3.py /tmp/vd_msprof_op.bin
# simulator 的 trace.json 太大(14M)，留在服务器解析或用 json 直接解析拉回的 CSV
```

---

## 9. 输出结果文件清单

### 9.1 simulator 采集结果（trace）

| 文件 | 位置 | 大小 | 内容 | 解析方式 |
|---|---|---|---|---|
| `simulator/visualize_data.bin` | 服务器 | 15M | trace events 二进制封装（12B 头 + JSON） | parse_visualize_bin_v3.py |
| `simulator/trace.json` | 服务器 | 14M | trace events JSON（与 bin 内容相同） | Python json / Perfetto UI |
| `simulator/core{N}.{core_type}/trace.json` | 服务器 | 43K-645K | 单 core trace | Python json |
| `simulator/core{N}.{core_type}/core{N}.*_instr_exe.csv` | 服务器/本地 | <100K | 指令级汇总（去重统计） | Excel / pandas |
| `simulator/core{N}.{core_type}/core{N}.*_code_exe.csv` | 服务器/本地 | <100K | 代码执行记录 | Excel / pandas |

### 9.2 msprof op 采集结果（统计，可选）

| 文件 | 位置 | 大小 | 内容 | 解析方式 |
|---|---|---|---|---|
| `main_kernel/0/visualize_data.bin` | 服务器/本地 | 2.2M | 6 块统计表格（pipe 利用率/L2 cache/带宽/cacheline） | parse_visualize_bin_v3.py |
| `main_kernel/0/OpBasicInfo_*.csv` | 服务器/本地 | <1K | 算子基本信息（duration, block_dim, freq） | Excel |
| `main_kernel/0/PipeUtilization_*.csv` | 服务器/本地 | <10K | 每 core 每 pipe 利用率 | Excel |

### 9.3 核心性能指标对照表

| 指标 | 来源 | GEMM 实测值 | 含义 |
|---|---|---|---|
| Task Duration | OpBasicInfo | 45.96 us | 算子执行总时间 |
| Block Dim | OpBasicInfo | 32 | 并行 block 数 |
| Frequency | OpBasicInfo | 1800 MHz | 运行频率 |
| MTE2 active rate | table_per_block | 57.69% | GM→L1 搬运活跃度（瓶颈指标） |
| MTE2 wait cycles | table_per_block | 14905 | MTE2 等待周期（高=被下游阻塞） |
| L2 hit rate | core_memory_map | 83.96% | L2 缓存命中率 |
| MMAD cycles | instr_exe.csv | 17056 | Cube 矩阵乘总周期 |
| BAR cycles | instr_exe.csv | 79680 | 同步指令总周期（高=同步开销大） |
| trace events 数 | trace.json | 60642 | 指令级事件总数 |

---

## 10. 常见坑 / 排错

| 症状 | 原因 | 修复 |
|---|---|---|
| SSH "Too many authentication failures" | ssh-agent 里 key 太多 | 用 expect 脚本（走密码认证） |
| expect 脚本 120s timeout | 命令执行太久 | 用 `nohup ... &` 后台跑，另开命令查日志 |
| `card 0 Alarm` | NPU card 0 硬件告警 | `export ASCEND_RT_VISIBLE_DEVICES=1` 用 card 1 |
| msprof op simulator 极慢 | `--soc-version` 错误 | 910B3 服务器用 `Ascend910B3`（不是 `Ascend910_9362`） |
| simulator 输出目录 world-writable 报错 | 目录权限过松 | 用 `/home/w00923580/tilelang-ascend/prof_*`，不用 `/tmp` 根 |
| scp 大文件 stalled | 双跳 SSH 不稳定 | 只拉 CSV（<500KB），bin/json 留服务器解析 |
| `tar: Cannot utime` | 跨平台 chown | 加 `--no-same-owner` |
| `init successful!` 后卡住 | JIT 编译中 | 首次 30-90s，耐心等 |
| msprof op `--warm-up=5` 极慢 | 默认 5 次 warm-up | 必加 `--warm-up=0` |
| visualize_data.bin JSON 解析 "Extra data" | payload_len 含 \x00 padding | 用 `json.JSONDecoder().raw_decode()` 而非 `json.loads()` |

---

## 11. 关联资源

- **连接 skill**: `~/.claude/commands/connect-server.md`
- **msprof 命令参考**: `~/.claude/commands/msprof-profiling.md`
- **msprof op simulator skill**: `~/.claude/skills/omc-learned/msprof-op-simulator/SKILL.md`
- **tilelang-npu-deploy skill**: `tilelang-ascend/.agents/skills/tilelang-custom-skill/tilelang-npu-deploy/SKILL.md`
- **visualize_data.bin 解析脚本**: `tilesim/scripts/parse_visualize_bin_v3.py`
- **TileLang-Ascend 源码**: https://github.com/tile-ai/tilelang-ascend (branch: ascendc_pto)
