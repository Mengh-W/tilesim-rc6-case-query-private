---
name: torch_op_modeling_audit
description: 审计并修正单个 ATen 算子在 tilesim torch 到 theo 链路的建模（数学语义、op 映射、成本模型），并产出审计卡片与在线表格行。当需要对某个 ATen 算子做源码语义核对、tilesim 映射现状检查、建模修正、验证与记录时使用。
---

# Torch Op Modeling Audit

## 范围

只处理 torch 链：`core/frontend/adaptor/pytorch/op_mapper.py`、`expansions/`、MIR、`core/backend/tile_op_costmodel/plain_ops/`、审计记录。不改工程模型文件与 `build/` 生成物。

## 路径约定

- `<TILESIM_ROOT>`：仓库根，用 `git rev-parse --show-toplevel` 解析。
- `<OPS_NN_ROOT>` / `<OPS_TRANSFORMER_ROOT>`：算子仓根（环境变量或参数传入），不写死机器路径。
- `<GOLDEN_ROOT>`：golden 仓根（`KERNELGEN_GOLDEN_ROOT` 环境变量或参数传入），golden 位于 `<GOLDEN_ROOT>/level3`、`<GOLDEN_ROOT>/level4`。
- 仓库内一律用相对 `<TILESIM_ROOT>` 的路径。

## 前置检查（git 树干净性）

执行审计/修改流程之前，先检查 git 树是否干净：

1. 运行 `git status --porcelain`；若存在任何未提交的修改（含未跟踪文件），**终止流程**，向用户报告工作区状态，由用户决定是否继续（清理、提交或忽略）。
2. 只有工作区干净时才继续后续审计与修改步骤。

## 工作流

### 1. 核对数学语义与接口（源码 + golden 算例优先）

1. 先确定该算子在本期 golden 中的真实接口：从 `<GOLDEN_ROOT>/level3|level4/<golden>.json`（或 `get_input_groups`）读出该算子的所有算例输入——shape/dtype 与 attrs（如 topk 的 k/dim/largest/sorted、reduce 的 dim/keepdim），产出接口结论：算子接收哪些参数、取值范围、输入输出 shape/dtype。
2. 建模接口必须显式承载**参与成本计算或决定语义分支的参数**（如 topk 的 k/dim/largest/sorted）：DIRECT_MAP 只传 opcode、无法携带 attrs；此类参数必须走 EXPANSION 或 DIRECT_OP_ATTRS 等效通道把 attrs 带进 TileOp，costmodel handler 从 TileOp attrs 读取，**禁止靠输出 shape 反推或直接忽略**。对成本无影响的纯语义参数（如 amax 的 dim/keepdim）不强制携带。
3. 定位源码 `<OPS_NN_ROOT>/<类别>/<op>/op_kernel/<arch>/`：arch32（A2/A3）优先，缺失则兜底 arch35（A5）并标注代际。
4. 抓主 kernel 核心计算路径：公式、归约/轴/边界分支、输入输出 shape/dtype；忽略性能优化细节与冷门分支。
5. 本地缺失时用命令行联网搜 CANN 开源仓（curl 等 CLI，不用浏览器）。
6. 产出：核心公式 + 分支语义 + 输入输出定义 + 接口参数表。

### 2. 核对 tilesim 现状

1. 查 `core/frontend/adaptor/pytorch/op_mapper.py`：映射为 direct / composite(expansion) / metadata / unknown。
2. trace 一个真实 golden，看展开的 TileOp 链。
3. 对照数学语义，差异分级 P0~P3；按正确语义写明输入输出含义与 shape。

### 3. 核对 costmodel（同层）

1. 查 TileOp 的后端 handler（`core/backend/tile_op_costmodel/plain_ops/`）。
2. 同层对比：源码 MicroAPI → VecOpType，参考 `core/backend/tile_op_costmodel/ascend_c_api/` 与 `docs/reference/a5_microapi_to_micro_instruction_mapping.md`。
3. 判断指令族/数据量口径是否合理，记录高估/低估点。

### 4. 修改与验证

1. 最小改动：优先 expansion 或 DIRECT_MAP，复用已有 TileOpCode。
2. 验证：`python -m py_compile` 改动文件；MIR 级检查（axis/展开链/attrs 是否显式携带）；真实 golden 回归（`output/export_golden_progress_csv.py --golden-root <GOLDEN_ROOT> --only <op>`）。
3. 时延前后对比：受控探针（旧实现 vs 新实现，同一 shape/dtype/加速器），记录 Δ。

### 5. 记录与提交（禁止自动 commit）

1. 写审计卡片 `output/Pytorch_theo_report/<op>_torch_modeling.md`，结构见下文“审计卡片结构”。
2. 生成完整在线表格行 `output/Pytorch_theo_report/<op>_torch_modeling.csv`（14 列全填），见下文“在线表格行”。
3. 在审计卡片末尾写“精简版 commit message”（见下文“审计卡片结构”）。
4. **禁止自动执行任何 git add/commit/push**：所有修改只留在工作区，由用户人工审核后自行提交；一个算子建议对应一个 commit，message 精简。

## 审计卡片结构（output/Pytorch_theo_report/<op>_torch_modeling.md）

- Step 1 数学语义：**“作用：… 公式：…”两点式**——作用写清算子的输入输出逻辑（做什么、归约/比较/变换的对象、输出是什么），公式用纯数学表达（主公式 + 常见特例/边界，如 p 范数的 p=2/1/∞）；目标是让没见过该算子的人一眼看懂，禁止口语化表述或把源码位置、golden 用法混进语义。另附源码出处（相对路径）+ 输入输出 shape/dtype；kernel 内部流程（CopyIn→…→CopyOut 等）可单独“核心路径”块保留。
- Step 2 tilesim 现状：映射方式 + TileOp 链 + 差异（P0~P3）。
- Step 3 costmodel：指令族映射 + 同层对比结论。
- 结论/修改建议。
- 修改记录：只记录**最新与本次审计前原版**的对比与一次性改动文件清单（相对路径），不逐轮累积中间方案。
- 修改前后时延对比：优先用 golden 实际算例（同一加速器）；算例输入过大可自行缩放 shape 保持代表性，并注明缩放。
- 精简版 commit message（卡片末尾）：一句英文提交信息，供用户审核后使用；**禁止自动提交**。

### 时延对比要求

- 优先使用 golden 实际算例（同一加速器）；算例输入过大时可自行缩放 shape，保持代表性并注明缩放。
- 旧实现 = 本次审计前原版链路，直接以 git 基线复现，不改仓库代码；必要时用探针复现旧展开链。
- 记录：算子 / 算例或形状（附输入 shape/dtype）/ 旧 latency / 新 latency / Δ。
- Δ=0 时说明原因（成本由数据量驱动，语义修复零成本），并指出语义收益。

## 在线表格行（14 列）

列序固定：`normalized_op, 是否修改, exec_class, support_level, occurrence_goldens, golden_list, mapping_kind, tile_op, costmodel, notes, 数学语义结论, 问题/差异, 修改文件, 修改内容`

### 生成完整行

1. 定位与复制（基线）：按 `normalized_op` 在 `output/torch_theo_aten_global_audit.csv` 中定位当前算子行，把该行 8 个审计列的**值**作为基线复制进 per-op CSV 对应列（列名固定：exec_class / support_level / occurrence_goldens / golden_list / mapping_kind / tile_op / costmodel / notes；只拉值，不拉表头）。全局 audit CSV 只作基线来源，**不需要刷新、不关心其后续状态**。
2. 覆盖更新：对照本次审计结果，凡本次审计改变的列（如 mapping_kind：direct→composite、tile_op 变化、support_level / costmodel / notes 等），把**审计后新值**写入 per-op CSV 对应列；未改变的列保持基线值不动。
3. 人工列：是否修改填“是/否”；**数学语义结论按“作用：… 公式：…”两点式**（与审计卡片 Step 1 同格式、可略精简），问题/差异 / 修改内容**内容从简**（每列一句话以内、关键词式，不写长句）；修改文件填相对路径。用 UTF-8 BOM 写 `output/Pytorch_theo_report/<op>_torch_modeling.csv`。

```python
import csv

op = "softmax"  # 替换为本次算子
with open("output/torch_theo_aten_global_audit.csv", encoding="utf-8-sig") as f:
    src = next(r for r in csv.DictReader(f) if r["normalized_op"] == op)
header = ["normalized_op", "是否修改", "exec_class", "support_level", "occurrence_goldens",
          "golden_list", "mapping_kind", "tile_op", "costmodel", "notes",
          "数学语义结论", "问题/差异", "修改文件", "修改内容"]
# 基线从全局 audit CSV 拉取（旧值）；本次审计改变的列在 row 中覆盖为审计后新值
row = {
    "normalized_op": op, "是否修改": "是",
    "exec_class": src["exec_class"], "support_level": src["support_level"],
    "occurrence_goldens": src["occurrence_goldens"], "golden_list": src["golden_list"],
    "mapping_kind": src["mapping_kind"], "tile_op": src["tile_op"],
    "costmodel": src["costmodel"], "notes": src["notes"],
    "数学语义结论": "<Step1 结论>", "问题/差异": "<Step2/3 差异>",
    "修改文件": "<相对路径>", "修改内容": "<改动摘要>",
}
with open(f"output/Pytorch_theo_report/{op}_torch_modeling.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerow(row)
```

### 同事操作

复制该 CSV 中**完整的一行**，到在线表格按 `normalized_op` **覆盖粘贴**（在线表格列结构与 CSV 一致）。

## 常见坑

- arch32 缺失时兜底 arch35，并标注代际（A5）。
- 对比必须在同一层（VecOpType 粒度）：tilesim costmodel 在 VecOpType，源码经 MicroAPI → VecOpType 翻译后再比。
- Δ=0 不代表没改：成本由数据量驱动，语义修复可能零成本变化，靠 MIR 级审计确认语义正确。
- 一个算子一个 commit，便于回溯与在线表格按 commit 关联。
- 不自动 commit/push：改动一律留在工作区，等用户人工审核；未经审核不得推远端。
- **参与成本计算或决定语义分支的算子参数**（如 topk 的 k/dim）必须显式建模进 TileOp attrs，禁止从输出 shape 反推（如 topk 的 k）或忽略；对成本无影响的纯语义参数（如 amax 的 dim/keepdim）不强制携带。
- 数学语义必须“作用 + 公式”两点式：作用讲清算子逻辑，公式用纯数学表达（含特例）；不要把源码路径、golden 用法、口语化描述混进语义。
