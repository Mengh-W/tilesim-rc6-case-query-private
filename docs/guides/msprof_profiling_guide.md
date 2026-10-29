---
name: tilelang-msprof-profiling
description: 通用的 TileLang-Ascend 算子性能采集 SKILL。在 CANN Lab 云实例（或任何具备 CANN + NPU 的远程服务器）上部署 tilelang-ascend，跑通算子，并用 msprof / msprof op / msprof op simulator 三种工具采集性能 trace。适用于任何 tilelang 算子的性能分析与瓶颈定位。
when_to_use: |
  当用户需要：
  - 在 Ascend NPU 上跑 tilelang 算子并采集性能数据
  - 分析 tilelang 算子的 AI Core pipe 利用率、指令级 trace
  - 对比不同 tile size / schedule 的性能差异
  - 为 tilelang 算子优化提供数据支撑
  使用本 SKILL。不适用于：纯 CPU 模拟、非 Ascend 硬件、非 tilelang 算子。
prerequisites:
  - 一台具备 CANN 工具链 + Ascend NPU 的远程服务器（CANN Lab 云实例 / 自管 910B 服务器 / 物理机均可）
  - 本地 SSH 可访问该服务器（密码或公钥）
  - 本地已 clone tilelang-ascend 源码
---

# TileLang-Ascend 算子 Profiling 通用 SKILL

## 0. 适用场景

本 SKILL 用于在任何 CANN + Ascend NPU 环境上，对 tilelang-ascend 编写的算子进行性能采集与分析。流程包含 5 个阶段：

1. **连接远程服务器**（占位，由用户根据实际环境填充）
2. **部署 tilelang-ascend**（打包 → 上传 → 编译）
3. **运行算子验证**（JIT 编译 + 数值正确性）
4. **三种 msprof 采集**（应用级 / 单算子级 / 指令级）
5. **性能数据解读**（pipe 利用率 + 瓶颈定位）

---

## 1. 连接远程服务器（待填充）

> 本节由用户根据实际环境填充。下面给出几种常见场景的模板。

### 1.1 场景 A: CANN Lab 云实例（VSCode Huawei Developer Space）

```bash
# SSH config 路径
SSH_CONFIG=~/.devenv/.ssh/config

# Host alias（每次实例重启会变，从 SSH config 第一条 Host 读取）
HOST_ALIAS=<填入实际 host alias，例如 devenvc_xxxx.yyyy.zzzz.0>

# 连接验证
ssh -F $SSH_CONFIG $HOST_ALIAS "echo connected; hostname; whoami"
```

**实例不可达时**：在 VSCode 通过 Huawei Developer Space 插件重连（gitcode.com/cann → 云开发需 Running）。

### 1.2 场景 B: 自管 910B 服务器（SSH 直连）

```bash
REMOTE_HOST=<填入 IP 或 hostname>
REMOTE_USER=<填入用户名>
REMOTE_PORT=<填入端口，默认 22>

ssh -p $REMOTE_PORT $REMOTE_USER@$REMOTE_HOST "echo connected; hostname"
```

### 1.3 场景 C: Docker 容器（双跳 SSH）

```bash
# 先登录宿主机，再 docker exec 进容器
ssh $JUMP_USER@$JUMP_HOST "docker exec $CONTAINER_NAME echo connected"
```

### 1.4 环境探测（连接后必做）

无论哪种场景，连接后先探测环境关键信息：

```bash
ssh <remote> "
echo '=== CANN 版本 ==='
ls -d /usr/local/Ascend/ascend-toolkit/* 2>/dev/null
ls -d /home/*/Ascend/cann-* 2>/dev/null

echo '=== NPU 硬件 ==='
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
npu-smi info 2>&1 | head -20

echo '=== Python ==='
which python3; python3 --version

echo '=== msprof ==='
which msprof 2>/dev/null
ls /usr/local/Ascend/ascend-toolkit/*/bin/msprof 2>/dev/null
ls /home/*/Ascend/cann-*/bin/msprof 2>/dev/null

echo '=== simulator 目录 ==='
find /usr/local/Ascend /home/*/Ascend -maxdepth 5 -type d -name 'simulator' 2>/dev/null
"
```

**记录关键信息**（后续步骤要用）：
- `CANN_HOME`：CANN 安装路径（如 `/home/developer/Ascend/cann-9.1.0`）
- `SOC_VERSION`：精确 SoC 型号（如 `Ascend910_9362`，用 `npu-smi info` 看）
- `CANN_VERSION`：CANN 版本号（如 `9.1.0`）
- `PYTHON_BIN`：可用 Python 路径

---

## 2. 部署 tilelang-ascend

### 2.1 本地打包（macOS / Linux）

```bash
cd <tilelang-ascend 源码本地路径>
tar --exclude='./.venv' --exclude='./build' --exclude='./dist' \
    --exclude='./*.egg-info' --exclude='./**/__pycache__' --exclude='./.git' \
    --exclude='./3rdparty/tvm/build' --exclude='./3rdparty/tvm/.git' \
    -czf /tmp/tilelang-ascend.tar.gz .
```

### 2.2 上传 + 远程解压

```bash
# 上传
scp <scp 参数> /tmp/tilelang-ascend.tar.gz <remote>:/tmp/

# 远程解压（--no-same-owner 必加，否则跨平台 chown 会失败）
ssh <remote> "mkdir -p <REMOTE_WORKDIR> && cd <REMOTE_WORKDIR> && \
  tar -xzf /tmp/tilelang-ascend.tar.gz --no-same-owner"
```

> `REMOTE_WORKDIR` 建议：`/home/<user>/work` 或 `/mnt/workspace/tilelang-ascend`，**避免 world-writable 目录**（如 `/tmp` 根目录），msprof 会拒绝写入。

### 2.3 准备 Python 环境

**优先用系统 Python**（如果 torch_npu 能装上）：

```bash
ssh <remote> "python3 -c 'import torch, torch_npu; print(torch_npu.__version__)'"
```

**如果系统 Python 有 ABI 问题（常见于 buildtools 自带 stdlib）**：建独立 venv：

```bash
ssh <remote> "set -e
# 找一个干净的 Python（/usr/local/bin/python3 或 miniconda）
/usr/local/bin/python3 -m venv /tmp/venv
/tmp/venv/bin/python -c 'import urllib.request; urllib.request.urlretrieve(\"https://bootstrap.pypa.io/get-pip.py\", \"/tmp/get-pip.py\")'
/tmp/venv/bin/python /tmp/get-pip.py
source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
/tmp/venv/bin/pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  torch==2.7.1 torch_npu==2.7.1.post4 pyyaml psutil decorator attrs scipy"
```

**验证 NPU 可见**：

```bash
ssh <remote> "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
<PYTHON_BIN> -c '
import torch, torch_npu
print(\"torch\", torch.__version__)
print(\"torch_npu\", torch_npu.__version__)
print(\"npu_available\", torch.npu.is_available())
p = torch.npu.get_device_properties(\"npu:0\")
print(\"device:\", p.name, \"cube_cores:\", p.cube_core_num)
'"
```

期望输出 `npu_available True` + 正确的 device name + cube_core_num。

### 2.4 编译 tilelang-ascend

```bash
ssh <remote> "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=\$CANN_HOME
export PATH=<含 PYTHON_BIN 的 bin 目录>:\$PATH
cd <REMOTE_WORKDIR>
nohup bash install_ascend.sh > /tmp/install.log 2>&1 &"
```

**监控编译进度**：

```bash
ssh <remote> "tail -20 /tmp/install.log"
```

期望日志末尾出现：
```
TileLang build completed successfully.
Installation script completed successfully.
```

编译耗时约 3-5 分钟（make -j<N>，N 为核数）。

**验证 tilelang import**：

```bash
ssh <remote> "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=\$CANN_HOME
export PATH=<含 PYTHON_BIN 的 bin 目录>:\$PATH
cd <REMOTE_WORKDIR> && source set_env.sh
<PYTHON_BIN> -c 'import tilelang; print(\"tilelang version:\", tilelang.__version__)'"
```

---

## 3. 运行算子验证

### 3.1 选择算子

tilelang-ascend 自带示例在 `examples/` 下：
- `examples/gemm/example_gemm.py` — FP16 GEMM（推荐冒烟用）
- `examples/flash_attention/` — Flash Attention
- 其他自定义算子

### 3.2 运行命令模板

```bash
ssh <remote> "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=\$CANN_HOME
export PATH=<含 PYTHON_BIN 的 bin 目录>:\$PATH
cd <REMOTE_WORKDIR> && source set_env.sh
<PYTHON_BIN> <算子脚本路径> [算子参数]"
```

### 3.3 成功标志

- 日志出现 `init successful!`（tilelang JIT 编译完成）
- 日志出现 `Kernel Output Match!`（数值正确性验证通过）
- 首次运行 30-90s JIT 编译，后续命中 cache 秒级返回

---

## 4. 三种 msprof 性能采集

三种工具适用场景不同，建议按顺序全部采集：

| 工具 | 粒度 | 耗时 | 输出大小 | 适用场景 |
|---|---|---|---|---|
| msprof 应用级 | 算子级 + AI Core 指标 | 1-2 min | ~1 MB | 全局视角，最通用 |
| msprof op 单算子级 | 单 kernel 硬件指标 | 1-3 min | 5-10 MB | 单算子深入分析 |
| msprof op simulator | 指令级 trace | 2-5 min | 30-50 MB | pipeline bubble / wait cycle 分析 |

### 4.1 msprof 应用级（Application-Level）

**用途**：采集整个应用的算子级 + AI Core 指标，最通用。

```bash
ssh <remote> "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=\$CANN_HOME
export PATH=<含 PYTHON_BIN 的 bin 目录>:\$PATH
cd <REMOTE_WORKDIR> && source set_env.sh
rm -rf prof_msprof && mkdir prof_msprof
msprof --output=<REMOTE_WORKDIR>/prof_msprof \
  --ascendcl=on --task-time=on --ai-core=on \
  <PYTHON_BIN> <算子脚本路径>"
```

**产出**：
- `mindstudio_profiler_output/op_summary_*.csv` — 每个算子的完整指标
- `mindstudio_profiler_output/op_statistic_*.csv` — 算子调用统计
- `mindstudio_profiler_output/task_time_*.csv` — 任务级时间
- `mindstudio_profiler_output/api_statistic_*.csv` — API 统计

### 4.2 msprof op 单算子级（Operator-Level）

**用途**：针对单个 kernel 采集硬件指标（PipeUtilization 等），生成 visualize_data.bin。

```bash
ssh <remote> "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=\$CANN_HOME
export PATH=<含 PYTHON_BIN 的 bin 目录>:\$PATH
cd <REMOTE_WORKDIR> && source set_env.sh
rm -rf prof_msprof_op && mkdir prof_msprof_op
msprof op --output=<REMOTE_WORKDIR>/prof_msprof_op \
  --aic-metrics=PipeUtilization \
  --application='<PYTHON_BIN> <算子脚本路径>' \
  --warm-up=0 --launch-count=2 --kill=on"
```

> **关键**：`--warm-up=0` 必加，默认 5 会每次重新编译 kernel 导致极慢。

**产出**：
- `<kernel_name>/0/OpBasicInfo_*.csv` — 算子基本信息（duration, block_dim, freq）
- `<kernel_name>/0/PipeUtilization_*.csv` — 每核每 pipe 的利用率
- `<kernel_name>/0/visualize_data.bin` — 二进制 trace（Chrome Trace Event 格式 + padding）
- `<kernel_name>/0/dump/` — 二进制 dump

### 4.3 msprof op simulator 指令级（Instruction-Level）

**用途**：功能模拟器采集每条指令的 trace，用于 pipeline bubble / wait cycle 分析。

```bash
ssh <remote> "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=\$CANN_HOME
export PATH=<含 PYTHON_BIN 的 bin 目录>:\$PATH
cd <REMOTE_WORKDIR> && source set_env.sh
rm -rf prof_msprof_sim && mkdir prof_msprof_sim
msprof op simulator --output=<REMOTE_WORKDIR>/prof_msprof_sim \
  --aic-metrics=PipeUtilization \
  --application='<PYTHON_BIN> <算子脚本路径>' \
  --soc-version=$SOC_VERSION \
  --launch-count=1 --kernel-name=<kernel_name> --timeout=10"
```

**关键参数**：
- `--soc-version`：**必须精确匹配硬件**（用 `npu-smi info` 查到的型号，如 `Ascend910_9362`）。不要用 `Ascend910B1` 这种老版本别名。
- `--kernel-name`：指定要模拟的 kernel（从 msprof op 输出里看）
- `--timeout=10`：单 kernel 模拟超时，避免无限等待
- 模拟器比真实硬件慢 3-10 倍，正常

**产出**：
- `simulator/trace.json` — 顶层聚合 trace（10-20 MB）
- `simulator/core{N}.{cubecore0,veccore0,veccore1}/trace.json` — 每 core trace
- `simulator/core{N}.{...}/core{N}.{...}_instr_exe.csv` — 每条指令执行记录
- `simulator/core{N}.{...}/core{N}.{...}_code_exe.csv` — 代码执行记录

### 4.4 采集结果拉回本地

```bash
# 远程打包
ssh <remote> "cd <REMOTE_WORKDIR> && tar -czf /tmp/tilelang_prof.tar.gz \
  prof_msprof prof_msprof_op prof_msprof_sim"

# 拉回本地
scp <scp 参数> <remote>:/tmp/tilelang_prof.tar.gz /tmp/

# 本地解压
mkdir -p <本地结果目录>
cd <本地结果目录> && tar -xzf /tmp/tilelang_prof.tar.gz
```

---

## 5. 性能数据解读

### 5.1 关键指标速查（msprof 应用级 op_summary.csv）

| 列名 | 含义 | 关注点 |
|---|---|---|
| Op Name | 算子名 | 找 `main_kernel` 或自定义 kernel 名 |
| Task Duration (us) | 算子执行时间 | 优化前后对比的核心指标 |
| Task Start Time (us) | 起始时间 | 多算子调度分析 |
| aic_mac_ratio | Cube 计算占比 | 越高越好，>0.5 算 compute bound |
| aic_mte2_ratio | GM→L1 搬运占比 | **高 = memory bound** |
| aic_mte1_ratio | L1→L0 搬运占比 | 反映数据布局 |
| aic_fixpipe_ratio | fixpipe 占比 | 反映后处理 |
| aiv_vector_ratio | Vector 计算占比 | vector 算子关注 |
| cube_utilization | Cube 综合利用率 | 越高越好 |

### 5.2 瓶颈定位决策树

```
看 aic_mte2_ratio
├─ > 0.4 → MTE2 bound（GM→L1 搬运瓶颈）
│         优化方向：减少 GM 搬运量 / T.Pipelined 双缓冲 / L1 prefetch
├─ aic_mac_ratio > 0.4 → Cube compute bound
│         优化方向：增大 tile / 提高 K 维复用
├─ aic_mte1_ratio > 0.3 → MTE1 bound（L1→L0 瓶颈）
│         优化方向：调整 L0 布局 / 减少 L1→L0 转换
└─ aiv_vector_ratio > 0.4 → Vector bound
          优化方向：vector 指令并行 / 减少 element-wise
```

### 5.3 msprof op 自动性能建议

msprof op 会在 `*.csv` 同目录生成建议（或在控制台输出），常见建议：
- `MTE1/MTE2/MTE3 bandwidth utilization lower than 80%` — 带宽未充分利用
- `aivector compute usage lower than 20%` — vector 计算低
- `cube utilization lower than 50%` — cube 计算低

### 5.4 指令级 trace 解读（simulator）

打开 `simulator/core0.cubecore0/core0.cubecore0_instr_exe.csv`：

| 列 | 含义 |
|---|---|
| instr | 指令名（如 `MOV_OUT_TO_L1_MULTI_ND2NZ` / `MAD` / `BAR`） |
| pipe | 所属 pipe（`MTE2` / `MTE1` / `MAC` / `ALL`） |
| call_count | 调用次数 |
| cycles | 总周期数 |
| running_time (us) | 实际耗时 |
| detail | 指令参数 |

**分析步骤**：
1. 按 cycles 降序排，找 top 5 指令
2. 看 top 指令的 pipe 分布，判断瓶颈 pipe
3. 对比 msprof 应用级的 ratio，应一致
4. 看 `BAR` 指令占比，过多说明同步开销大

---

## 6. 常见坑 / 排错

| 症状 | 原因 | 修复 |
|---|---|---|
| `npu-smi: error while loading libc_sec.so` | 缺 driver lib 路径 | `export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH` |
| `ImportError: _ctypes ... undefined symbol` | buildtools stdlib ABI 错位 | 建独立 venv（见 2.3） |
| `tar: Cannot utime: Operation not permitted` | tar 尝试 chown 到源平台 uid | 加 `--no-same-owner` |
| `init successful!` 后没下文 | 算子在 JIT 编译 | 第一次 30-90s，耐心等 |
| msprof op 极慢 | 默认 `--warm-up=5` | 必加 `--warm-up=0` |
| msprof op simulator 报 world-writable | 输出目录权限过松 | 用 `/home/<user>/work/prof_xxx`，不用 `/tmp` 根或 `/mnt/workspace/` |
| msprof op simulator `--soc-version` 报错 | 用了老版本别名（如 `Ascend910B1`） | 改用精确型号（如 `Ascend910_9362`），用 `npu-smi info` 查 |
| msprof op 找不到 kernel | `--application` 路径错 | 用绝对路径或 `cd` 后再跑 |
| SSH 连接失败 | 隧道断开 / 服务器宕机 | CANN Lab: VSCode 重连；自管服务器: 检查网络 |
| `TileLang build failed` | CANN 版本不匹配 | 确认 `ASCEND_HOME_PATH` 指向正确 CANN，`source set_env.sh` |
| `No module named 'tilelang'` | 没 source set_env.sh | `cd <REMOTE_WORKDIR> && source set_env.sh` |

---

## 7. 通用命令模板（一图流）

以下变量需提前确定：
- `SSH_CMD`：SSH 连接命令前缀（含 config / port / user）
- `CANN_HOME`：CANN 安装路径
- `SOC_VERSION`：NPU 精确型号
- `PYTHON_BIN`：Python 解释器路径
- `REMOTE_WORKDIR`：远程工作目录
- `KERNEL_NAME`：要采集的 kernel 名

```bash
# === 一次性环境设置（每次新 session 必做）===
$SSH_CMD "source $CANN_HOME/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:\$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=\$CANN_HOME
export PATH=\$(dirname $PYTHON_BIN):\$PATH
cd $REMOTE_WORKDIR && source set_env.sh && \
$PYTHON_BIN <算子脚本>"
```

```bash
# === msprof 应用级 ===
$SSH_CMD "... <环境设置> ...
msprof --output=$REMOTE_WORKDIR/prof_msprof \
  --ascendcl=on --task-time=on --ai-core=on \
  $PYTHON_BIN <算子脚本>"
```

```bash
# === msprof op 单算子级 ===
$SSH_CMD "... <环境设置> ...
msprof op --output=$REMOTE_WORKDIR/prof_msprof_op \
  --aic-metrics=PipeUtilization \
  --application='$PYTHON_BIN <算子脚本>' \
  --warm-up=0 --launch-count=2 --kill=on"
```

```bash
# === msprof op simulator 指令级 ===
$SSH_CMD "... <环境设置> ...
msprof op simulator --output=$REMOTE_WORKDIR/prof_msprof_sim \
  --aic-metrics=PipeUtilization \
  --application='$PYTHON_BIN <算子脚本>' \
  --soc-version=$SOC_VERSION \
  --launch-count=1 --kernel-name=$KERNEL_NAME --timeout=10"
```

---

## 8. 环境变量速查表

每次新 SSH session 必须设置的完整环境变量：

```bash
# CANN 环境
source $CANN_HOME/set_env.sh

# NPU driver 库
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH

# tilelang 编译期需要
export ASCEND_HOME_PATH=$CANN_HOME

# Python venv
export PATH=$(dirname $PYTHON_BIN):$PATH

# tilelang 运行期需要
cd $REMOTE_WORKDIR && source set_env.sh
```

---

## 9. 扩展：多算子对比 / 参数扫描

### 9.1 不同 tile size 对比

修改算子脚本的 tile 参数（如 `block_M`, `block_N`, `K_L1`），每次跑 msprof 应用级，记录 `Task Duration`：

```python
# 在算子脚本里参数化
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--block-m', type=int, default=128)
parser.add_argument('--block-n', type=int, default=256)
parser.add_argument('--k-l1', type=int, default=64)
args = parser.parse_args()
# ... 用 args.block_m 等构造 kernel
```

```bash
for BM in 64 128 256; do
  for BN in 128 256; do
    $SSH_CMD "... <环境> ...
    msprof --output=$REMOTE_WORKDIR/prof_bm${BM}_bn${BN} \
      --ai-core=on $PYTHON_BIN <算子脚本> --block-m $BM --block-n $BN"
  done
done
```

### 9.2 汇总 CSV

```bash
$SSH_CMD "cd $REMOTE_WORKDIR && \
  for d in prof_bm*_bn*; do
    bm=\$(echo \$d | sed 's/.*bm\([0-9]*\).*/\1/')
    bn=\$(echo \$d | sed 's/.*bn\([0-9]*\).*/\1/')
    dur=\$(grep main_kernel \$d/*/mindstudio_profiler_output/op_summary_*.csv | awk -F, '{print \$5}')
    echo \"\$bm,\$bn,\$dur\"
  done > sweep_results.csv"
```

---

## 10. 关联文档

- TileLang-Ascend README: `tilelang-ascend/README.md`
- TileLang-Ascend Programming Guide: `tilelang-ascend/docs/TileLang-Ascend Programming Guide.md`
- tilelang-npu-deploy skill: `tilelang-ascend/.agents/skills/tilelang-custom-skill/tilelang-npu-deploy/SKILL.md`
- tilelang-env-check skill: `tilelang-ascend/.agents/skills/tilelang-custom-skill/tilelang-env-check/SKILL.md`
- cannlab skill: `~/.claude/commands/cannlab.md`
- msprof-op-simulator skill: `~/.claude/skills/omc-learned/msprof-op-simulator/SKILL.md`
- msprof-profiling command: `~/.claude/commands/msprof-profiling.md`

---

## 附录 A: 第一次使用本 SKILL 的检查清单

- [ ] 远程服务器可 SSH 登录
- [ ] 远程有 CANN 工具链（`$CANN_HOME/bin/msprof` 存在）
- [ ] 远程 NPU 可见（`npu-smi info` 输出正常）
- [ ] 远程 Python 能 import torch + torch_npu
- [ ] 本地 tilelang-ascend 源码已打包上传
- [ ] 远程 `bash install_ascend.sh` 编译成功
- [ ] `import tilelang` 成功
- [ ] 算子能跑通（`Kernel Output Match!`）
- [ ] msprof 应用级采集成功（op_summary.csv 生成）
- [ ] msprof op 单算子级采集成功（PipeUtilization.csv 生成）
- [ ] msprof op simulator 采集成功（trace.json 生成）
- [ ] 采集结果已拉回本地

## 附录 B: 输出目录结构参考

```
<本地结果目录>/
├── prof_msprof/               ← msprof 应用级（~1 MB）
│   └── PROF_<timestamp>_<id>/
│       └── mindstudio_profiler_output/
│           ├── op_summary_*.csv
│           ├── op_statistic_*.csv
│           ├── task_time_*.csv
│           └── api_statistic_*.csv
├── prof_msprof_op/            ← msprof op 单算子级（5-10 MB）
│   └── OPPROF_<timestamp>_<id>/
│       └── <kernel_name>/0/
│           ├── OpBasicInfo_*.csv
│           ├── PipeUtilization_*.csv
│           ├── visualize_data.bin
│           └── dump/
└── prof_msprof_sim/           ← msprof op simulator 指令级（30-50 MB）
    └── OPPROF_<timestamp>_<id>/
        └── simulator/
            ├── trace.json
            └── core{N}.{cubecore0,veccore0,veccore1}/
                ├── trace.json
                ├── core{N}.*_instr_exe.csv
                └── core{N}.*_code_exe.csv
```
