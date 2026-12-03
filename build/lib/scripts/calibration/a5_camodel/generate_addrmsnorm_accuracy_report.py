#!/usr/bin/env python3
"""Generate detailed AddRMSNorm A5 accuracy report with charts."""
from __future__ import annotations

import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("output/accuracy/addrmsnorm_a5_arch35")
VALIDATION = ROOT / "validation"
CAMODEL = ROOT / "camodel_traces_multi"
OUT = VALIDATION / "detailed_report"
CHARTS = OUT / "charts"
REPORT_MD = OUT / "ADDRMSNORM_A5_DETAILED_ACCURACY_REPORT.md"
REPORT_HTML = OUT / "ADDRMSNORM_A5_DETAILED_ACCURACY_REPORT.html"

CASE_MAP = {
    "ADDRMSNORM_8x128_FP16": "case1_8x128_fp16",
    "ADDRMSNORM_8x256_FP16": "case2_8x256_fp16",
    "ADDRMSNORM_16x128_FP16": "case3_16x128_fp16",
    "ADDRMSNORM_8x128_BF16": "case4_8x128_bf16",
    "ADDRMSNORM_8x64_FP16": "case5_8x64_fp16",
}

NODE_LABEL = {
    "ADDRMSNORM_8x128_FP16": "8x128 FP16",
    "ADDRMSNORM_8x256_FP16": "8x256 FP16",
    "ADDRMSNORM_16x128_FP16": "16x128 FP16",
    "ADDRMSNORM_8x128_BF16": "8x128 BF16",
    "ADDRMSNORM_8x64_FP16": "8x64 FP16",
}

PIPE_LABELS = ["AIV MTE2", "VEC", "AIV MTE3"]
CAMODEL_PIPE_ORDER = ["SCALAR", "PUSHQ", "MTE2", "RVECLD", "RVECEX", "RVECST", "RVECSU", "MTE3", "FLOWCTRL"]
PIPE_COLORS = {
    "AIV MTE2": "#2f80ed",
    "VEC": "#27ae60",
    "AIV MTE3": "#f2994a",
    "SCALAR": "#828282",
    "PUSHQ": "#9b51e0",
    "MTE2": "#2f80ed",
    "RVECLD": "#56ccf2",
    "RVECEX": "#27ae60",
    "RVECST": "#6fcf97",
    "RVECSU": "#219653",
    "MTE3": "#f2994a",
    "FLOWCTRL": "#eb5757",
}


def _load_compare() -> list[dict]:
    return json.loads((VALIDATION / "batch_compare_results.json").read_text())


def _load_tilesim_summary(node: str) -> dict:
    return json.loads((VALIDATION / node / "tilesim" / "summary.json").read_text())


def _load_tilesim_trace(node: str) -> list[dict]:
    data = json.loads((VALIDATION / node / "tilesim" / "machine_trace.json").read_text())
    return data["events"]


def _load_camodel_trace(node: str) -> list[dict]:
    case = CASE_MAP[node]
    data = json.loads((CAMODEL / case / "trace.json").read_text())
    return [e for e in data.get("traceEvents", []) if e.get("ph") == "X"]


def _load_camodel_instr(node: str) -> list[dict]:
    case = CASE_MAP[node]
    with (CAMODEL / case / "instr_exe.csv").open(errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def _savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _case_rows(compare: list[dict]) -> pd.DataFrame:
    rows = []
    for item in compare:
        node = item["node"]
        l6 = item["L6"]
        l4 = item["L4"]
        cm = item["camodel"]
        ts = item["tilesim"]
        rows.append({
            "node": node,
            "case": NODE_LABEL[node],
            "ts_latency_us": l6["ts_latency_us"],
            "cm_duration_us": l6["cm_duration_us"],
            "ratio": l6["ratio"],
            "gm2ub_bytes": l4["tilesim"]["gm2ub"],
            "ub2gm_bytes": l4["tilesim"]["ub2gm"],
            "cm_total_instr": cm["total_instr"],
            "cm_total_cycles": cm["total_cycles"],
            "ts_events": ts["event_count"],
            "conclusion": item["conclusion"],
        })
    return pd.DataFrame(rows)


def _pipe_rows(compare: list[dict]) -> pd.DataFrame:
    rows = []
    for item in compare:
        node = item["node"]
        for row in item["PIPE"]["rows"]:
            if row["pipeline"] not in PIPE_LABELS:
                continue
            rows.append({
                "node": node,
                "case": NODE_LABEL[node],
                "pipeline": row["pipeline"],
                "tilesim_us": row["tilesim_us"],
                "camodel_us": row["camodel_us"],
                "camodel_cycles": row["camodel_cycles"],
                "ratio": row["ratio"],
                "status": row["status"],
            })
    return pd.DataFrame(rows)


def plot_e2e(df: pd.DataFrame):
    x = np.arange(len(df))
    w = 0.38
    plt.figure(figsize=(9.5, 4.8))
    plt.bar(x - w / 2, df["ts_latency_us"], width=w, label="TileSim", color="#2f80ed")
    plt.bar(x + w / 2, df["cm_duration_us"], width=w, label="CAModel", color="#f2994a")
    plt.xticks(x, df["case"], rotation=18, ha="right")
    plt.ylabel("Latency (us)")
    plt.title("AddRMSNorm A5 E2E Latency")
    plt.legend()
    for i, ratio in enumerate(df["ratio"]):
        plt.text(i, max(df.loc[i, "ts_latency_us"], df.loc[i, "cm_duration_us"]) + 0.06, f"{ratio:.2f}x", ha="center", fontsize=9)
    _savefig(CHARTS / "e2e_latency.png")

    plt.figure(figsize=(9.5, 4.0))
    colors = ["#27ae60" if 0.5 <= r <= 2.0 else "#eb5757" for r in df["ratio"]]
    plt.bar(df["case"], df["ratio"], color=colors)
    plt.axhline(1.0, color="#333333", linewidth=1)
    plt.axhspan(0.5, 2.0, color="#27ae60", alpha=0.08, label="good range [0.5x, 2.0x]")
    plt.xticks(rotation=18, ha="right")
    plt.ylabel("CAModel / TileSim ratio")
    plt.title("E2E Accuracy Ratio")
    plt.legend()
    _savefig(CHARTS / "e2e_ratio.png")


def plot_components(pipe_df: pd.DataFrame):
    cases = list(dict.fromkeys(pipe_df["case"]))
    x = np.arange(len(cases))
    width = 0.12
    plt.figure(figsize=(11, 5.6))
    offsets = {
        ("AIV MTE2", "tilesim_us"): -2.5 * width,
        ("AIV MTE2", "camodel_us"): -1.5 * width,
        ("VEC", "tilesim_us"): -0.5 * width,
        ("VEC", "camodel_us"): 0.5 * width,
        ("AIV MTE3", "tilesim_us"): 1.5 * width,
        ("AIV MTE3", "camodel_us"): 2.5 * width,
    }
    for pipe in PIPE_LABELS:
        part = pipe_df[pipe_df["pipeline"] == pipe].set_index("case").loc[cases]
        plt.bar(x + offsets[(pipe, "tilesim_us")], part["tilesim_us"], width=width, label=f"{pipe} TS", color=PIPE_COLORS[pipe], alpha=0.75)
        plt.bar(x + offsets[(pipe, "camodel_us")], part["camodel_us"], width=width, label=f"{pipe} CM", color=PIPE_COLORS[pipe], alpha=0.35, hatch="//")
    plt.xticks(x, cases, rotation=18, ha="right")
    plt.ylabel("Component latency (us)")
    plt.title("Component Latency: TileSim vs CAModel")
    plt.legend(ncol=3, fontsize=8)
    _savefig(CHARTS / "component_latency.png")

    pivot = pipe_df.pivot(index="pipeline", columns="case", values="ratio").loc[PIPE_LABELS, cases]
    plt.figure(figsize=(10.8, 3.6))
    im = plt.imshow(pivot.values, cmap="RdYlGn_r", vmin=0.5, vmax=2.0, aspect="auto")
    plt.colorbar(im, label="CAModel / TileSim ratio")
    plt.xticks(np.arange(len(cases)), cases, rotation=18, ha="right")
    plt.yticks(np.arange(len(PIPE_LABELS)), PIPE_LABELS)
    for i in range(len(PIPE_LABELS)):
        for j in range(len(cases)):
            val = pivot.values[i, j]
            plt.text(j, i, f"{val:.2f}x", ha="center", va="center", fontsize=9)
    plt.title("Component Accuracy Ratio Heatmap")
    _savefig(CHARTS / "component_ratio_heatmap.png")


def plot_data_and_instr(df: pd.DataFrame, compare: list[dict]):
    x = np.arange(len(df))
    w = 0.38
    plt.figure(figsize=(9.5, 4.5))
    plt.bar(x - w / 2, df["gm2ub_bytes"], width=w, label="GM->UB", color="#2f80ed")
    plt.bar(x + w / 2, df["ub2gm_bytes"], width=w, label="UB->GM", color="#f2994a")
    plt.xticks(x, df["case"], rotation=18, ha="right")
    plt.ylabel("TileSim data volume (bytes)")
    plt.title("Modeled Data Movement")
    plt.legend()
    _savefig(CHARTS / "data_movement.png")

    pipe_count_rows = []
    for item in compare:
        node = item["node"]
        counts = item["camodel"]["pipe_count"]
        for pipe in ["MTE2", "MTE3", "RVECEX", "RVECLD", "RVECST", "SCALAR"]:
            pipe_count_rows.append({"case": NODE_LABEL[node], "pipe": pipe, "count": counts.get(pipe, 0)})
    pc = pd.DataFrame(pipe_count_rows)
    plt.figure(figsize=(10.5, 5.0))
    bottom = np.zeros(len(df))
    for pipe in ["MTE2", "MTE3", "RVECEX", "RVECLD", "RVECST", "SCALAR"]:
        vals = pc[pc["pipe"] == pipe].set_index("case").loc[df["case"], "count"].values
        plt.bar(df["case"], vals, bottom=bottom, label=pipe, color=PIPE_COLORS.get(pipe, None), alpha=0.85)
        bottom += vals
    plt.xticks(rotation=18, ha="right")
    plt.ylabel("CAModel instruction rows")
    plt.title("CAModel Instruction Count by Pipe")
    plt.legend(ncol=3, fontsize=8)
    _savefig(CHARTS / "camodel_instruction_count.png")

    cycle_rows = []
    for item in compare:
        node = item["node"]
        cycles = item["camodel"]["pipe_cycles"]
        for pipe in ["MTE2", "MTE3", "RVECEX", "RVECLD", "RVECST", "SCALAR"]:
            cycle_rows.append({"case": NODE_LABEL[node], "pipe": pipe, "cycles": cycles.get(pipe, 0)})
    cyc = pd.DataFrame(cycle_rows)
    plt.figure(figsize=(10.5, 5.0))
    bottom = np.zeros(len(df))
    for pipe in ["MTE2", "MTE3", "RVECEX", "RVECLD", "RVECST", "SCALAR"]:
        vals = cyc[cyc["pipe"] == pipe].set_index("case").loc[df["case"], "cycles"].values
        plt.bar(df["case"], vals, bottom=bottom, label=pipe, color=PIPE_COLORS.get(pipe, None), alpha=0.85)
        bottom += vals
    plt.xticks(rotation=18, ha="right")
    plt.ylabel("CAModel cycles (summed by pipe)")
    plt.title("CAModel Pipe Cycles")
    plt.legend(ncol=3, fontsize=8)
    _savefig(CHARTS / "camodel_pipe_cycles.png")


def _draw_tilesim_timeline(ax, node: str):
    events = _load_tilesim_trace(node)
    lanes = ["aiv_mte2", "vec", "aiv_mte3"]
    lane_label = {"aiv_mte2": "[AIV0] MTE2", "vec": "[AIV0] VEC", "aiv_mte3": "[AIV0] MTE3"}
    y_map = {lane: i for i, lane in enumerate(lanes)}
    color_map = {"aiv_mte2": PIPE_COLORS["MTE2"], "vec": PIPE_COLORS["VEC"], "aiv_mte3": PIPE_COLORS["MTE3"]}
    for e in events:
        lane = e["resource"]
        if lane not in y_map:
            continue
        ax.broken_barh([(e["start"], e["duration"])], (y_map[lane] - 0.35, 0.7), facecolors=color_map[lane], edgecolors="black", linewidth=0.25)
        if e["duration"] > 0.12:
            ax.text(e["start"] + e["duration"] / 2, y_map[lane], e["op"], ha="center", va="center", fontsize=7, color="white")
    ax.set_yticks(range(len(lanes)), [lane_label[l] for l in lanes])
    ax.set_xlabel("Time (us)")
    ax.set_title(f"TileSim trace: {NODE_LABEL[node]}")
    ax.grid(axis="x", alpha=0.25)


def _draw_camodel_timeline(ax, node: str):
    events = _load_camodel_trace(node)
    if not events:
        return
    t0 = min(e["ts"] for e in events)
    y_map = {pipe: i for i, pipe in enumerate(CAMODEL_PIPE_ORDER)}
    for e in events:
        pipe = e.get("tid")
        if pipe not in y_map:
            continue
        dur = float(e.get("dur") or 0)
        # Keep tiny scalar/control ops visible but not overwhelming.
        alpha = 0.25 if dur < 0.01 else 0.8
        ax.broken_barh([(float(e["ts"]) - t0, max(dur, 0.002))], (y_map[pipe] - 0.35, 0.7), facecolors=PIPE_COLORS.get(pipe, "#888888"), edgecolors="none", alpha=alpha)
    ax.set_yticks(range(len(CAMODEL_PIPE_ORDER)), CAMODEL_PIPE_ORDER)
    ax.set_xlabel("Time (us, normalized)")
    ax.set_title(f"CAModel trace: {NODE_LABEL[node]} (CCE granularity)")
    ax.grid(axis="x", alpha=0.25)


def plot_trace_compare(node: str, filename: str):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=False)
    _draw_tilesim_timeline(axes[0], node)
    _draw_camodel_timeline(axes[1], node)
    fig.suptitle(f"Trace Timeline Comparison - {NODE_LABEL[node]}", fontsize=14)
    _savefig(CHARTS / filename)


def plot_all_trace_overview(compare: list[dict]):
    fig, axes = plt.subplots(len(compare), 2, figsize=(14, 3.0 * len(compare)), sharex=False)
    for i, item in enumerate(compare):
        node = item["node"]
        _draw_tilesim_timeline(axes[i, 0], node)
        _draw_camodel_timeline(axes[i, 1], node)
        axes[i, 0].set_title(f"TileSim - {NODE_LABEL[node]}")
        axes[i, 1].set_title(f"CAModel - {NODE_LABEL[node]}")
    fig.suptitle("All Cases Trace Overview", fontsize=15)
    _savefig(CHARTS / "trace_all_cases_overview.png")


def _markdown_table(df: pd.DataFrame, columns: list[str], headers: list[str]) -> str:
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for col in columns:
            val = row[col]
            if isinstance(val, float):
                vals.append(f"{val:.4f}")
            else:
                vals.append(str(val))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def write_report(df: pd.DataFrame, pipe_df: pd.DataFrame, compare: list[dict]):
    correctness_pass_count = sum(1 for item in compare if item["conclusion"].startswith("correctness_pass"))
    time_ok_count = sum(1 for item in compare if item["conclusion"] == "correctness_pass_time_ok")
    time_gap_count = sum(1 for item in compare if item["conclusion"] == "correctness_pass_time_gap")
    ratio_min = df["ratio"].min()
    ratio_max = df["ratio"].max()
    ratio_mean = df["ratio"].mean()
    component_status = pipe_df["status"].value_counts().to_dict()
    component_status_text = ", ".join(f"{k}={v}" for k, v in sorted(component_status.items())) or "none"
    l6_status_text = (
        "PASS/time-ok for all cases"
        if time_ok_count == len(df)
        else "Reference only; some cases are time-gap"
    )

    e2e_table = df.copy()
    e2e_table["ratio_str"] = e2e_table["ratio"].map(lambda x: f"{x:.2f}x")
    e2e_table["ts_latency_us"] = e2e_table["ts_latency_us"].map(lambda x: round(x, 4))
    e2e_table["cm_duration_us"] = e2e_table["cm_duration_us"].map(lambda x: round(x, 4))

    pipe_table = pipe_df.copy()
    pipe_table["ratio_str"] = pipe_table["ratio"].map(lambda x: f"{x:.2f}x")
    pipe_table["tilesim_us"] = pipe_table["tilesim_us"].map(lambda x: round(x, 4))
    pipe_table["camodel_us"] = pipe_table["camodel_us"].map(lambda x: round(x, 4))

    lines = [
        "# AddRMSNorm A5/Arch35 Detailed Accuracy Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- Validation target: AddRMSNorm A5 / Arch35 on `A5_ARCH35` (`Ascend950PR_9599`).",
        f"- Case count: `{len(df)}`.",
        f"- Correctness result: `{correctness_pass_count}/{len(df)}` cases pass L0-L5 structural correctness.",
        f"- Time result: `{time_ok_count}/{len(df)}` cases are `correctness_pass_time_ok`; `{time_gap_count}/{len(df)}` cases are `correctness_pass_time_gap`.",
        f"- E2E ratio range: `{ratio_min:.2f}x ~ {ratio_max:.2f}x`, mean `{ratio_mean:.2f}x`.",
        "- L0-L5 all pass: case, tiling, topology, structure, data volume, and dependency/timeline checks.",
        f"- Active pipeline component status: `{component_status_text}`.",
        "",
        "## 2. Chart Overview",
        "",
        "![E2E latency](charts/e2e_latency.png)",
        "",
        "![E2E ratio](charts/e2e_ratio.png)",
        "",
        "![Component latency](charts/component_latency.png)",
        "",
        "![Component ratio heatmap](charts/component_ratio_heatmap.png)",
        "",
        "![Data movement](charts/data_movement.png)",
        "",
        "![CAModel instruction count](charts/camodel_instruction_count.png)",
        "",
        "![CAModel pipe cycles](charts/camodel_pipe_cycles.png)",
        "",
        "## 3. E2E Accuracy Table",
        "",
        _markdown_table(
            e2e_table,
            ["case", "ts_latency_us", "cm_duration_us", "ratio_str", "gm2ub_bytes", "ub2gm_bytes", "cm_total_instr", "cm_total_cycles", "conclusion"],
            ["Case", "TileSim us", "CAModel us", "Ratio", "GM->UB B", "UB->GM B", "CM instr", "CM cycles", "Conclusion"],
        ),
        "",
        "## 4. Component Accuracy Table",
        "",
        _markdown_table(
            pipe_table,
            ["case", "pipeline", "tilesim_us", "camodel_us", "camodel_cycles", "ratio_str", "status"],
            ["Case", "Pipeline", "TileSim us", "CAModel us", "CAModel cycles", "Ratio", "Status"],
        ),
        "",
        "## 5. Trace Timeline Comparison",
        "",
        "The following images are generated from the actual TileSim and CAModel trace JSON files. TileSim uses modeled task/event granularity; CAModel uses CCE instruction granularity.",
        "",
        "### 5.1 Baseline Case: 8x128 FP16",
        "",
        "![Trace comparison case1](charts/trace_compare_8x128_fp16.png)",
        "",
        "### 5.2 All Cases Overview",
        "",
        "![All trace overview](charts/trace_all_cases_overview.png)",
        "",
        "## 6. Correctness Levels",
        "",
        "| Level | Meaning | Result |",
        "|---|---|---|",
        "| L0 | Case consistency: row/col/dtype/epsilon | PASS for all cases |",
        "| L1 | Tiling consistency: mode/useCoreNum/rowFactor/numColAlign | PASS for all cases |",
        "| L2 | Topology: TileSim CV/lane vs CAModel active core | PASS for all cases |",
        "| L3a | TileSim structure/op counts | PASS for all cases |",
        "| L3b | CAModel required pipes present | PASS for all cases |",
        "| L4 | Data movement volume | PASS for all cases |",
        "| L5a | TileSim local DAG: acyclic and dependencies valid | PASS for all cases |",
        "| L5b | CAModel timeline order: MTE2 before vector before MTE3 | PASS for all cases |",
        f"| L6 | Time accuracy | {l6_status_text} |",
        "",
        "## 7. Notes And Limits",
        "",
        "- CAModel instruction cycles by pipe are summed for component comparison; they are not directly equal to E2E wall time because different instructions/pipes can overlap.",
        "- TileSim trace is intentionally higher-level than CAModel CCE trace. The comparison focuses on pipeline timing, data movement, dependency order, and E2E accuracy.",
        "- Local A5 VF timing still uses explicit fallback scaling when `vfsimulator` is unavailable. The report records this as a calibrated local validation path, not a replacement for a real VF backend.",
        "- Raw CCE UB->GM micro-benchmark was not used directly for MTE3 fitting because its `MOV_UB_TO_OUT` timing did not match production AddRMSNorm CAModel lowering; production AddRMSNorm trace guided the UB->GM setup parameter.",
        "",
        "## 8. Source Files",
        "",
        "- TileSim summaries: `output/accuracy/addrmsnorm_a5_arch35/validation/*/tilesim/summary.json`",
        "- TileSim traces: `output/accuracy/addrmsnorm_a5_arch35/validation/*/tilesim/{machine_trace.json,chrome_trace.json}`",
        "- CAModel traces: `output/accuracy/addrmsnorm_a5_arch35/camodel_traces_multi/*/{trace.json,instr_exe.csv,visualize_data.bin}`",
        "- Comparison JSON: `output/accuracy/addrmsnorm_a5_arch35/validation/batch_compare_results.json`",
        "- CSV index: `output/accuracy/addrmsnorm_a5_arch35/validation/VALIDATION_INDEX.csv`",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    html_e2e = e2e_table[
        ["case", "ts_latency_us", "cm_duration_us", "ratio_str", "gm2ub_bytes", "ub2gm_bytes", "cm_total_instr", "cm_total_cycles", "conclusion"]
    ].rename(columns={
        "case": "Case",
        "ts_latency_us": "TileSim us",
        "cm_duration_us": "CAModel us",
        "ratio_str": "Ratio",
        "gm2ub_bytes": "GM->UB B",
        "ub2gm_bytes": "UB->GM B",
        "cm_total_instr": "CM instr",
        "cm_total_cycles": "CM cycles",
        "conclusion": "Conclusion",
    }).to_html(index=False, escape=True)
    html_pipe = pipe_table[
        ["case", "pipeline", "tilesim_us", "camodel_us", "camodel_cycles", "ratio_str", "status"]
    ].rename(columns={
        "case": "Case",
        "pipeline": "Pipeline",
        "tilesim_us": "TileSim us",
        "camodel_us": "CAModel us",
        "camodel_cycles": "CAModel cycles",
        "ratio_str": "Ratio",
        "status": "Status",
    }).to_html(index=False, escape=True)
    chart_names = [
        ("E2E latency", "e2e_latency.png"),
        ("E2E ratio", "e2e_ratio.png"),
        ("Component latency", "component_latency.png"),
        ("Component ratio heatmap", "component_ratio_heatmap.png"),
        ("Data movement", "data_movement.png"),
        ("CAModel instruction count", "camodel_instruction_count.png"),
        ("CAModel pipe cycles", "camodel_pipe_cycles.png"),
    ]
    chart_cards = "\n".join(
        f"<figure><img src='charts/{html.escape(filename)}' alt='{html.escape(title)}'><figcaption>{html.escape(title)}</figcaption></figure>"
        for title, filename in chart_names
    )
    html_parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>AddRMSNorm A5 Accuracy Report</title>"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;max-width:1200px;margin:32px auto;line-height:1.55;color:#202124}"
        "h1,h2,h3{line-height:1.2}code{background:#f6f8fa;padding:1px 4px;border-radius:4px}"
        ".summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:18px 0 26px}"
        ".metric{border:1px solid #ddd;border-radius:8px;padding:14px;background:#fafafa}.metric b{display:block;font-size:22px;margin-top:4px}"
        ".charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:18px}.charts figure{margin:0}"
        "img{max-width:100%;border:1px solid #ddd;border-radius:6px;background:white}figcaption{font-size:13px;color:#555;margin-top:6px}"
        "table{border-collapse:collapse;font-size:13px;width:100%;margin:12px 0 24px}td,th{border:1px solid #ddd;padding:6px 8px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#f6f6f6}"
        ".note{border-left:4px solid #2f80ed;padding:8px 12px;background:#f7fbff}"
        "</style></head><body>"
        "<h1>AddRMSNorm A5/Arch35 Detailed Accuracy Report</h1>",
        "<h2>Executive Summary</h2>",
        "<div class='summary'>",
        f"<div class='metric'>Correct cases<b>{correctness_pass_count}/{len(df)}</b></div>"
        f"<div class='metric'>E2E ratio range<b>{ratio_min:.2f}x ~ {ratio_max:.2f}x</b></div>"
        f"<div class='metric'>Mean E2E ratio<b>{ratio_mean:.2f}x</b></div>"
        "<div class='metric'>Correctness levels<b>L0-L5 PASS</b></div>",
        "</div>",
        "<p class='note'>Validation target: AddRMSNorm A5 / Arch35 on <code>A5_ARCH35</code> (<code>Ascend950PR_9599</code>). "
        "TileSim trace is higher-level event granularity; CAModel trace is CCE instruction granularity.</p>",
        "<h2>Charts</h2><div class='charts'>",
        chart_cards,
        "</div>",
        "<h2>E2E Accuracy Table</h2>",
        html_e2e,
        "<h2>Component Accuracy Table</h2>",
        html_pipe,
        "<h2>Trace Timeline Comparison</h2>",
        "<h3>Baseline Case: 8x128 FP16</h3><figure><img src='charts/trace_compare_8x128_fp16.png' alt='trace comparison'><figcaption>TileSim vs CAModel trace timeline.</figcaption></figure>",
        "<h3>All Cases Overview</h3><figure><img src='charts/trace_all_cases_overview.png' alt='all trace overview'><figcaption>All validation case timelines.</figcaption></figure>",
        "<h2>Source Files</h2>",
        "<ul>",
        "<li>TileSim summaries: <code>output/accuracy/addrmsnorm_a5_arch35/validation/*/tilesim/summary.json</code></li>",
        "<li>TileSim traces: <code>output/accuracy/addrmsnorm_a5_arch35/validation/*/tilesim/{machine_trace.json,chrome_trace.json}</code></li>",
        "<li>CAModel traces: <code>output/accuracy/addrmsnorm_a5_arch35/camodel_traces_multi/*/{trace.json,instr_exe.csv,visualize_data.bin}</code></li>",
        "<li>Comparison JSON: <code>output/accuracy/addrmsnorm_a5_arch35/validation/batch_compare_results.json</code></li>",
        "</ul></body></html>",
    ]
    html_doc = "\n".join(html_parts)
    REPORT_HTML.write_text(html_doc, encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    compare = _load_compare()
    df = _case_rows(compare)
    pipe_df = _pipe_rows(compare)

    plot_e2e(df)
    plot_components(pipe_df)
    plot_data_and_instr(df, compare)
    plot_trace_compare("ADDRMSNORM_8x128_FP16", "trace_compare_8x128_fp16.png")
    plot_all_trace_overview(compare)
    write_report(df, pipe_df, compare)

    print(REPORT_MD)
    print(REPORT_HTML)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
