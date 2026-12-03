#!/usr/bin/env python3
"""Unified authoritative golden runner (PyTorch -> TS-MIR -> roofline).

融合 run_pytorch_theoretical_golden_single / _detail 的唯一权威入口：
单 golden 调试与 L3/L4 批量全量共用同一套行为与输出口径，消除不同用户
"忘传参数 / 路径不同 / strict 不一致"导致的结果差异。

一致性约定（所有机器行为一致，不猜测）：
- --golden-root 必填：不传直接报错退出，无兜底路径；
- 默认 strict=True（--no-strict 显式关闭），未映射 op 记为 error；
- 默认开启 Snowcat GEMM GA 寻优；--no-ga 关闭后按芯片配置及输入 dtype
  选择基本 Cube 分块（910B1 INT8: [16,16,32,2,1,1,1]，FP16/BF16 的 K=16，FP32 的 K=8）；
- 默认 accelerator = 910B1.yaml（可 --accelerator 覆盖）；
- 固定随机种子（torch/random/numpy = 0），golden 输入生成可复现；
- 输出统一：JSONL（per-case，含总时延 + 9 个组件时延 + data_transfer）
  + _cases.csv（逐 case 明细）+ _summary.csv（逐 golden 汇总）。
- 可选 --collect-flops 在同一次 FX/MIR 上附带 cube FLOPs；--flops-only
  只做 FLOPs、跳过理论时延评估（不触发 GEMM GA）。

范围控制：
- 默认 L3/L4 全部算子、全部 case（启动时打印范围与预计耗时提示，不交互确认）；
- 名称以 `_old` 结尾的归档 golden 不参与批量扫描；对比时显式加载文件。
- --golden <name|idx> 可多次：按完整算子名、文件 stem 或序号精确匹配；
- --cases N：每个算子只跑前 N 个 case（默认全量）；
- --case-list a,b,c：精确 case 集合（优先于 --cases/--start-case）；
- --start-case N：从第 N 个 case 开始（配合 --cases 做切片/续跑）。
- --levels level4：只跑指定层级（默认 level3,level4）。
- --skip-contains kda,gdn：按名称任意位置、大小写不敏感过滤算子；
- --skip-roofline：跳过全部 `*_roofline`；
- --operator-timeout 1200：限制整个算子（全部 case 合计）的墙钟时间。

依赖：st.py 保留作为公共加载函数来源（discover/load/prepare）。

Usage
-----
    # 全量 L3/L4（提示后直接开跑）
    python scripts/validation/theoretical/pytorch_golden.py \
        --golden-root /path/to/ascendc-kernelgen-data/npu_benchmark

    # 只跑两个算子，每算子前 3 个 case
    python scripts/validation/theoretical/pytorch_golden.py \
        --golden-root /path/to/npu_benchmark --golden LSTM --golden Abs --cases 3

    # 关闭 strict
    python scripts/validation/theoretical/pytorch_golden.py \
        --golden-root /path/to/npu_benchmark --golden Abs --no-strict

    # 关闭 GEMM GA，按 dtype 使用基本 Cube 分块（不寻优）
    python scripts/validation/theoretical/pytorch_golden.py \
        --golden-root /path/to/npu_benchmark --no-ga

    # L4 全量 FLOPs（strict、无 timeout、无 GA）
    python scripts/validation/theoretical/pytorch_golden.py \
        --golden-root /path/to/npu_benchmark --levels level4 --flops-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import signal
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[3])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.validation.theoretical.pytorch_golden_st import (
    load_golden_module,
    prepare_golden_case,
    prepare_meta_case,
)

GOLDEN_MODEL_RE = re.compile(r"^(?P<idx>\d+)_(?P<name>.+)\.py$")


def discover_goldens(golden_root: str):
    """(level, stem, py_path, json_path) for level3/level4 goldens.

    st.discover_golden_models 要求同名 json 存在；*_roofline.py 复用旧版
    json（无同名 _roofline.json），*_zzp.py 复用同名无后缀版本的 json。
    同一层级、序号和基础名称同时存在普通版与 *_zzp.py 时，仅保留 *_zzp.py，
    并把所有 *_zzp.py 排在运行队列前面。仍无 json 则 json_path=None
    （case 数按 1 计，输入走 golden get_input_groups）。
    """
    found = []
    for level in ("level4", "level3"):
        level_dir = os.path.join(golden_root, level)
        if not os.path.isdir(level_dir):
            continue
        selected = {}
        for fname in sorted(os.listdir(level_dir)):
            m = GOLDEN_MODEL_RE.match(fname)
            if not m or m.group("name").lower().endswith("_old"):
                continue
            idx = m.group("idx")
            stem = m.group("name")
            is_zzp = stem.lower().endswith("_zzp")
            base_stem = stem[:-4] if is_zzp else stem
            py_path = os.path.join(level_dir, fname)
            json_path = os.path.join(level_dir, f"{idx}_{stem}.json")
            if not os.path.exists(json_path):
                json_stem = base_stem.replace("_roofline", "")
                alt = os.path.join(level_dir, f"{idx}_{json_stem}.json")
                json_path = alt if os.path.exists(alt) else None
            key = (idx, base_stem)
            if key not in selected or is_zzp:
                selected[key] = (level, stem, py_path, json_path)
        found.extend(selected.values())
    return sorted(
        found,
        key=lambda item: (
            not item[1].lower().endswith("_zzp"),
            0 if item[0] == "level4" else 1,
            os.path.basename(item[2]),
        ),
    )

COMPONENT_FIELDS = [
    "aic_time",
    "aic_cube_time",
    "aic_mte2_time",
    "aic_mte1_time",
    "aic_fixpipe_time",
    "aiv_time",
    "aiv_vec_time",
    "aiv_mte2_time",
    "aiv_mte3_time",
]

DT_COLUMN_MAP = [
    ("GM_2_UB", "data_transfer_GM2UB_us"),
    ("UB_2_L2", "data_transfer_UB2L2_us"),
    ("GM_2_L2", "data_transfer_GM2L2_us"),
    ("L2_2_L1", "data_transfer_L2L1_us"),
    ("L0C_2_L2", "data_transfer_L0C2L2_us"),
    ("L2_2_UB", "data_transfer_L2UB_us"),
]

DEFAULT_ACCELERATOR = "core/config/arc_config/910B1/910B1.yaml"
DEFAULT_OUT_STEM = "output/torch_theo_golden_detail"


class OperatorTimeout(BaseException):
    """Hard per-operator wall-clock limit; bypass per-case Exception handlers."""


def _operator_timeout_handler(signum, frame):
    del signum, frame
    raise OperatorTimeout("operator exceeded wall-clock limit")


def _log(msg: str) -> None:
    print(msg, flush=True)


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def run_case(
    model, sample_inputs, accelerator: str, strict: bool,
    fallback_to_legacy_fx: bool, enable_gemm_ga: bool = True,
    aiv_mte23_parallel: bool = False,
    collect_flops: bool = False, flops_only: bool = False,
    loop_handling: str = "auto",
):
    """Trace/build MIR once, then derive latency and/or FLOPs."""
    from core.common.backend_config import BackendConfig, EvalConfig, resolve_backend
    from core.frontend.adaptor.pytorch.pipeline import (
        TheoFrontendConfig,
        evaluate_mir_roofline,
        pt_to_mir,
    )

    backend_config = BackendConfig(
        accelerator=accelerator,
        eval_config=EvalConfig(
            enable_gemm_ga=enable_gemm_ga,
            aiv_mte23_parallel=aiv_mte23_parallel,
        ),
    )
    mir_result = pt_to_mir(
        model_fn=model,
        sample_inputs=sample_inputs,
        theo_frontend_config=TheoFrontendConfig(
            strict=strict, fallback_to_legacy_fx=fallback_to_legacy_fx,
            loop_handling=loop_handling,
        ),
    )
    report = mir_result.frontend_report
    rec = {
        "frontend": report.get("frontend", ""),
        "fallback_from": report.get("fallback_from", ""),
        "auto_loop": report.get("auto_loop", {}),
        "fx_aten_extract_s": round(mir_result.fx_aten_extract_s, 6),
        "mir_build_s": round(mir_result.mir_build_s, 6),
        "theoretical_eval_s": 0.0,
        "flops_count_s": 0.0,
    }

    if not flops_only:
        eval_start = time.perf_counter()
        result = evaluate_mir_roofline(mir_result, backend_config=backend_config)
        rec["theoretical_eval_s"] = round(time.perf_counter() - eval_start, 6)
        rec["latency_us"] = float(result.latency)
        for f in COMPONENT_FIELDS:
            rec[f"{f}_us"] = float(getattr(result, f, 0.0) or 0.0)
        rec["data_transfer"] = dict(result.data_transfer or {})

    if collect_flops or flops_only:
        from core.frontend.adaptor.pytorch.pipeline import count_mir_flops

        flops_start = time.perf_counter()
        arc = resolve_backend(backend_config).hardware.config
        summary = count_mir_flops(mir_result, arc)
        rec.update(
            flops_status="partial" if summary.dispatch_errors else "ok",
            tileop_count=summary.tileop_count,
            cube_flops=summary.cube_flops,
            cube_macs=summary.cube_macs,
            cube_fractal_work_units=summary.cube_fractal_work_units,
            dispatch_errors=" | ".join(summary.dispatch_errors),
        )
        rec["flops_count_s"] = round(time.perf_counter() - flops_start, 6)
    return rec, None


def run_one_case(
    mod, case_idx, json_path, torch, accelerator, strict,
    enable_gemm_ga: bool = True,
    aiv_mte23_parallel: bool = False,
    collect_flops: bool = False, flops_only: bool = False,
    loop_handling: str = "auto",
):
    """Run one case with meta fast-path and real-tensor fallback.

    json_path=None（复用旧 json 的 *_roofline golden）时跳过 meta 快路径，
    直接走 golden get_input_groups 真实输入。
    Returns (rec_or_None, error, elapsed_s); elapsed_s is the whole-case wall
    time (prepare + trace/eval), recorded for failed cases too.
    """
    t0 = time.perf_counter()
    if json_path is not None:
        try:
            model, meta_inputs = prepare_meta_case(mod, case_idx, torch, json_path)
            rec, err = run_case(
                model, meta_inputs, accelerator, strict,
                fallback_to_legacy_fx=False, enable_gemm_ga=enable_gemm_ga,
                aiv_mte23_parallel=aiv_mte23_parallel,
                collect_flops=collect_flops, flops_only=flops_only,
                loop_handling=loop_handling,
            )
            if err is not None:
                raise RuntimeError(err)
            return rec, None, time.perf_counter() - t0
        except Exception:
            pass
    model, sample_inputs = prepare_golden_case(mod, case_idx, torch)
    try:
        rec, err = run_case(
            model, sample_inputs, accelerator, strict,
            fallback_to_legacy_fx=True, enable_gemm_ga=enable_gemm_ga,
            aiv_mte23_parallel=aiv_mte23_parallel,
            collect_flops=collect_flops, flops_only=flops_only,
            loop_handling=loop_handling,
        )
        if err is not None:
            raise RuntimeError(err)
        return rec, None, time.perf_counter() - t0
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0


def match_golden(level, stem, args, idx=None) -> bool:
    """Apply level-independent include/exclude rules to one golden stem."""
    del level
    if args.skip_roofline and stem.lower().endswith("_roofline"):
        return False
    stem_lower = stem.lower()
    if args.skip_contains:
        terms = [x.strip().lower() for x in args.skip_contains.split(",") if x.strip()]
        if any(term in stem_lower for term in terms):
            return False
    if args.skip_goldens:
        for skip in args.skip_goldens.split(","):
            skip = skip.strip()
            if skip and (stem == skip or stem.startswith(skip)):
                return False
    if not args.golden:
        return True
    numbered_stem = f"{idx}_{stem}" if idx is not None else None
    return any(
        arg == stem or arg == idx or arg == numbered_stem
        for arg in args.golden
    )


def _persist_case(out_f, rec) -> None:
    """Durably append one case so a later timeout/process stop cannot lose it."""
    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out_f.flush()
    os.fsync(out_f.fileno())


def _append_operator_timeout_records(
    records, out_f, level, stem, case_indexes, start_pos, timeout_s, elapsed_s,
):
    """Record the interrupted case and every unstarted case, then move on."""
    for pos in range(start_pos, len(case_indexes)):
        case_idx = case_indexes[pos]
        is_current = pos == start_pos
        rec = {
            "level": level,
            "golden": stem,
            "case_idx": case_idx,
            "ok": False,
            "elapsed_s": round(elapsed_s, 6) if is_current else 0.0,
            "error": (
                f"OPERATOR_TIMEOUT: exceeded {timeout_s}s wall limit"
                if is_current
                else f"SKIP: operator exceeded {timeout_s}s wall limit"
            ),
        }
        records.append(rec)
        _persist_case(out_f, rec)


def run_golden_cases(level, stem, py_path, json_path, torch, args, out_f):
    """Run selected cases of one golden; write each rec to out_f as JSONL."""
    if args.enable_gemm_ga:
        from core.backend.tile_op_costmodel.plain_ops.cube_op import (
            begin_gemm_ga_case,
            reset_gemm_ga_warm_start,
        )
        reset_gemm_ga_warm_start()

    if json_path is not None:
        with open(json_path, "r", encoding="utf-8") as f:
            case_count = sum(1 for line in f if line.strip())
    else:
        case_count = 1
    if case_count == 0:
        case_count = 1

    if args.case_list:
        case_indexes = [int(x) for x in args.case_list.split(",") if x.strip()]
    else:
        stop_at = case_count
        if args.cases > 0:
            stop_at = min(case_count, args.start_case + args.cases)
        case_indexes = list(range(args.start_case, stop_at))

    operator_start = time.perf_counter()
    if args.operator_timeout > 0:
        signal.signal(signal.SIGALRM, _operator_timeout_handler)
        signal.alarm(args.operator_timeout)

    mod = None
    try:
        mod = load_golden_module(py_path, stem)
    except OperatorTimeout:
        records = []
        _append_operator_timeout_records(
            records, out_f, level, stem, case_indexes, 0,
            args.operator_timeout, time.perf_counter() - operator_start,
        )
        signal.alarm(0)
        return records, {
            "case_count": case_count, "selected": len(case_indexes),
            "ok": 0, "err": 1 if case_indexes else 0,
            "skipped": max(0, len(case_indexes) - 1), "timed_out": True,
        }
    except Exception as exc:
        # 模块加载失败（如缺 torch_npu）：该算子全部 case 记为 error 后继续。
        records = []
        for case_idx in case_indexes:
            rec = {"level": level, "golden": stem, "case_idx": case_idx, "ok": False,
                   "elapsed_s": 0.0,
                   "error": f"load failed: {type(exc).__name__}: {exc}"}
            records.append(rec)
            _persist_case(out_f, rec)
        if args.operator_timeout > 0:
            signal.alarm(0)
        return records, {
            "case_count": case_count, "selected": len(case_indexes),
            "ok": 0, "err": len(case_indexes), "skipped": 0, "timed_out": False,
        }

    records = []
    ok = err = skipped = 0
    current_pos = 0
    try:
        for current_pos, case_idx in enumerate(case_indexes):
            rec = {"level": level, "golden": stem, "case_idx": case_idx, "ok": False,
                   "elapsed_s": 0.0, "error": ""}
            if args.max_tensor_elems > 0 and json_path is not None:
                try:
                    with open(json_path, "r", encoding="utf-8") as jf:
                        case_lines = [l for l in jf if l.strip()]
                    case_def = json.loads(case_lines[case_idx])
                    max_elems = 0
                    for inp in case_def.get("inputs", []):
                        if inp.get("type") == "tensor":
                            e = 1
                            for s in inp["shape"]:
                                e *= s
                            max_elems = max(max_elems, e)
                    if max_elems > args.max_tensor_elems:
                        rec["error"] = (
                            f"SKIP: largest input tensor has {max_elems} elems "
                            f"> max_tensor_elems={args.max_tensor_elems} (memory guard)"
                        )
                        records.append(rec)
                        _persist_case(out_f, rec)
                        skipped += 1
                        continue
                except Exception as exc:
                    rec["error"] = f"case-def read failed: {type(exc).__name__}: {exc}"
                    records.append(rec)
                    _persist_case(out_f, rec)
                    err += 1
                    continue
            if args.enable_gemm_ga:
                begin_gemm_ga_case()
            latency_rec, error, elapsed_s = run_one_case(
                mod, case_idx, json_path, torch, args.accelerator, args.strict,
                enable_gemm_ga=args.enable_gemm_ga,
                aiv_mte23_parallel=args.aiv_mte23_parallel,
                collect_flops=args.collect_flops or args.flops_only,
                flops_only=args.flops_only,
                loop_handling=getattr(args, "loop_handling", "auto"),
            )
            rec["elapsed_s"] = round(elapsed_s, 6)
            if error is not None:
                rec["error"] = error
                err += 1
            else:
                rec.update(latency_rec)
                flops_partial = args.flops_only and rec.get("flops_status") == "partial"
                rec["ok"] = not flops_partial
                if flops_partial:
                    rec["error"] = f"FLOPs partial: {rec.get('dispatch_errors', '')}"
                    err += 1
                else:
                    ok += 1
            records.append(rec)
            _persist_case(out_f, rec)
    except OperatorTimeout:
        elapsed = time.perf_counter() - operator_start
        timeout_start = len(records)
        _append_operator_timeout_records(
            records, out_f, level, stem, case_indexes, timeout_start,
            args.operator_timeout, elapsed,
        )
        err += 1
        skipped += max(0, len(case_indexes) - timeout_start - 1)
        timed_out = True
    else:
        timed_out = False
    finally:
        if args.operator_timeout > 0:
            signal.alarm(0)

    stats = {
        "case_count": case_count,
        "selected": len(case_indexes),
        "ok": ok,
        "err": err,
        "skipped": skipped,
        "timed_out": timed_out,
    }
    return records, stats


def summarize_golden(level, stem, records):
    """Aggregate one golden's per-case records into a summary row."""
    lats = []
    cube_flops = []
    cube_macs = []
    cube_work = []
    total_elapsed = 0.0
    err_kinds = []
    for r in records:
        try:
            total_elapsed += float(r.get("elapsed_s") or 0.0)
        except (TypeError, ValueError):
            pass
        if r.get("ok") and r.get("latency_us") is not None:
            try:
                lats.append(float(r["latency_us"]))
            except (TypeError, ValueError):
                pass
        for key, target in (
            ("cube_flops", cube_flops),
            ("cube_macs", cube_macs),
            ("cube_fractal_work_units", cube_work),
        ):
            if r.get(key) not in (None, ""):
                try:
                    target.append(float(r[key]))
                except (TypeError, ValueError):
                    pass
        if not r.get("ok"):
            e = r.get("error", "")
            if e.startswith("OPERATOR_TIMEOUT:"):
                err_kinds.append("算子整体超时")
            elif e.startswith("SKIP: operator exceeded"):
                err_kinds.append("算子超时后跳过")
            elif e.startswith("SKIP:"):
                err_kinds.append("超大shape按需跳过")
            else:
                m = re.search(r"op: '([^']+)'", e)
                err_kinds.append(f"算子不支持: {m.group(1)}" if m else (e[:40] or "未知错误"))
    kinds = Counter(err_kinds)
    note = "；".join(f"{k}×{v}" for k, v in kinds.most_common(3)) if kinds else ""
    success_count = sum(bool(r.get("ok")) for r in records)
    flops_requested = any(r.get("flops_status") for r in records)
    flops_complete = sum(r.get("flops_status") == "ok" for r in records)
    return {
        "level": level,
        "golden": stem,
        "算例总数": len(records),
        "成功算例数": success_count,
        "完整": "是" if records and success_count == len(records) else "否",
        "latency_min_us": min(lats) if lats else "",
        "latency_max_us": max(lats) if lats else "",
        "latency_mean_us": f"{sum(lats) / len(lats):.6f}" if lats else "",
        "latency_sum_us": f"{sum(lats):.6f}" if lats else "",
        "FLOPs完整": (
            "是" if flops_requested and flops_complete == len(records)
            else "否" if flops_requested else ""
        ),
        "cube_flops_sum": f"{sum(cube_flops):.6g}" if cube_flops else "",
        "cube_macs_sum": f"{sum(cube_macs):.6g}" if cube_macs else "",
        "cube_fractal_work_units_sum": f"{sum(cube_work):.6g}" if cube_work else "",
        "总运行时长_s": f"{total_elapsed:.3f}",
        "说明": note,
    }


def write_case_detail_csv(records, path):
    """Flatten per-case records into the case-detail CSV layout."""
    dt_keys = [k for k, _ in DT_COLUMN_MAP]
    extra_keys = sorted(
        {k for r in records for k in (r.get("data_transfer") or {}) if k not in dt_keys}
    )
    fieldnames = (
        [
            "level", "golden", "case_idx", "status", "frontend", "fallback_from",
            "latency_us", "elapsed_s", "fx_aten_extract_s", "mir_build_s",
            "theoretical_eval_s", "flops_count_s", "flops_status", "tileop_count",
            "cube_flops", "cube_macs", "cube_fractal_work_units", "dispatch_errors",
        ]
        + [f"{f}_us" for f in COMPONENT_FIELDS]
        + [col for _, col in DT_COLUMN_MAP]
        + [f"data_transfer_{k}_us" for k in extra_keys]
        + ["error"]
    )
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            dt = r.get("data_transfer") or {}
            row = {c: r.get(c, "") for c in fieldnames}
            row["status"] = (
                "error" if not r.get("ok")
                else "partial" if r.get("flops_status") == "partial"
                else "ok"
            )
            for k, col in DT_COLUMN_MAP:
                row[col] = dt.get(k, "")
            for k in extra_keys:
                row[f"data_transfer_{k}_us"] = dt.get(k, "")
            w.writerow(row)


def write_golden_summary_csv(rows, path):
    fieldnames = [
        "level", "golden", "算例总数", "成功算例数", "完整",
        "latency_min_us", "latency_max_us", "latency_mean_us", "latency_sum_us",
        "FLOPs完整", "cube_flops_sum", "cube_macs_sum", "cube_fractal_work_units_sum",
        "总运行时长_s", "说明",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--golden-root", required=True,
        help="npu_benchmark 根目录（必填，无兜底路径；须含 level3/level4）。",
    )
    parser.add_argument(
        "--levels", default="level3,level4",
        help="逗号分隔的运行层级：level3,level4（默认两者都跑）。",
    )
    parser.add_argument("--golden", action="append", default=[],
                        help="按完整算子名、文件 stem 或序号精确选择（可多次）。默认全量。")
    parser.add_argument("--skip-goldens", default="",
                        help="逗号分隔的算子名（stem 前缀），跳过不跑（耗时长的算子用）。")
    parser.add_argument(
        "--skip-contains", default="",
        help="逗号分隔的名称子串，大小写不敏感；stem 包含任一子串即跳过。",
    )
    parser.add_argument(
        "--skip-roofline", action="store_true",
        help="跳过名称以 _roofline 结尾的 golden。",
    )
    parser.add_argument("--cases", type=int, default=0,
                        help="每个算子只跑前 N 个 case（默认 0=全量）。")
    parser.add_argument("--case-list", default="",
                        help="精确 case 集合，如 0,1,3（优先于 --cases/--start-case）。")
    parser.add_argument("--start-case", type=int, default=0,
                        help="从第 N 个 case 开始（配合 --cases 做切片/续跑）。")
    parser.add_argument("--no-strict", dest="strict", action="store_false",
                        help="关闭 strict（未映射 op 静默跳过）。默认 strict。")
    parser.add_argument(
        "--no-ga", dest="enable_gemm_ga", action="store_false",
        help=("关闭 Snowcat GEMM 遗传算法寻优，按芯片配置及输入 dtype 使用基本 Cube 分块"
              "（910B1 INT8 的 K=32，FP16/BF16 的 K=16，FP32 的 K=8）；默认开启 GA。"),
    )
    parser.add_argument(
        "--loop-handling", choices=("auto", "off", "force"), default="auto",
        help=("Python range 循环处理：auto 自动压缩并在不安全时回退，"
              "off 关闭，force 要求必须压缩；默认 auto。"),
    )
    parser.add_argument(
        "--aiv-mte23-parallel", action="store_true",
        help=("允许AIV侧MTE2与MTE3并行，AIV时间按"
              "max(VEC,MTE2,MTE3)聚合；默认关闭，按max(VEC,MTE2+MTE3)。"),
    )
    metric_group = parser.add_mutually_exclusive_group()
    metric_group.add_argument(
        "--collect-flops", action="store_true",
        help="复用每个 case 的同一份 MIR，同时输出理论时延和 cube FLOPs。",
    )
    metric_group.add_argument(
        "--flops-only", action="store_true",
        help="只输出 cube FLOPs，跳过理论时延评估；不运行 GEMM GA。",
    )
    parser.add_argument("--accelerator", default=DEFAULT_ACCELERATOR,
                        help=f"加速器 yaml（默认 {DEFAULT_ACCELERATOR}）。")
    parser.add_argument("--max-tensor-elems", type=int, default=0,
                        help="跳过输入张量元素数超过 N 的算例（防 OOM；0 关闭）。")
    parser.add_argument(
        "--operator-timeout", type=int, default=0,
        help="每个算子的整体运行上限（秒，覆盖其全部 case；0 不限制）。",
    )
    parser.add_argument("--out", default=DEFAULT_OUT_STEM,
                        help=f"输出文件前缀（生成 <out>.jsonl / <out>_cases.csv / "
                             f"<out>_summary.csv；默认 {DEFAULT_OUT_STEM}）。")
    args = parser.parse_args(argv)

    if not _torch_available():
        _log("[golden] torch is not importable in this environment -> no-op exit (0).")
        return 0
    import torch

    # ── 必填校验：golden-root 无兜底 ──
    golden_root = args.golden_root
    if not os.path.isdir(golden_root):
        _log(f"[golden] ERROR: --golden-root 不存在: {golden_root}")
        return 2
    wanted_levels = {x.strip() for x in args.levels.split(",") if x.strip()}
    invalid_levels = wanted_levels - {"level3", "level4"}
    if not wanted_levels or invalid_levels:
        _log(f"[golden] ERROR: --levels 仅支持 level3,level4，当前为 {args.levels!r}")
        return 2
    if args.operator_timeout < 0:
        _log("[golden] ERROR: --operator-timeout 必须 >= 0")
        return 2
    missing = [lv for lv in sorted(wanted_levels) if not os.path.isdir(os.path.join(golden_root, lv))]
    if missing:
        _log(f"[golden] ERROR: --golden-root 缺少目录: {', '.join(missing)}")
        return 2

    # ── 固定随机种子：输入生成可复现（跨机器一致） ──
    torch.manual_seed(0)
    random.seed(0)
    try:
        import numpy as np
        np.random.seed(0)
    except Exception:
        pass

    # ── torch_npu shim：无条件调用，内部按硬件路由 ──
    # mac/win（无 torch_npu）自动注入完整 shim；NPU 服务器（有真实
    # torch_npu）apply_npu_patch 自动 no-op，不影响真实 NPU 执行。
    # 注意：硬件判断须在 apply_npu_patch 之前做（注入后 fake 模块
    # __spec__ 为 None，find_spec 会抛 ValueError）。
    import importlib.util
    has_torch_npu = importlib.util.find_spec("torch_npu") is not None
    from core.frontend.adaptor.pytorch.golden_npu_shim import apply_npu_patch
    apply_npu_patch(torch)

    accelerator = args.accelerator
    if not os.path.isabs(accelerator):
        accelerator = os.path.join(REPO_ROOT, accelerator)
    if not os.path.isfile(accelerator):
        _log(f"[golden] ERROR: accelerator 配置不存在: {accelerator}")
        return 2
    # 后续每个 case 可能从任意工作目录运行；统一传绝对路径给 backend。
    args.accelerator = accelerator

    # 权威入口只覆盖 level3/level4（level1/level2 与 migration 目录不在范围）。
    models = [
        m for m in discover_goldens(golden_root)
        if m[0] in wanted_levels and match_golden(
            m[0], m[1], args,
            idx=os.path.basename(m[2]).split("_", 1)[0],
        )
    ]
    total_cases = 0
    for _, _, _, json_path in models:
        if args.case_list:
            total_cases += len([x for x in args.case_list.split(",") if x.strip()])
            continue
        if json_path is None:
            total_cases += 1
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                n = sum(1 for line in f if line.strip())
        except Exception:
            n = 1
        total_cases += max(1, n) if args.cases <= 0 else min(max(1, n), args.cases)

    # ── 启动提示（不交互确认） ──
    _log(f"[golden] golden-root = {golden_root}")
    level_desc = ",".join(sorted(wanted_levels))
    _log(f"[golden] 范围: {len(models)} 个算子, 约 {total_cases} 个 case "
         f"({level_desc}; --golden/--cases 可裁剪)")
    _log(f"[golden] 单进程串行, 全量预计 1~6 小时 (KdaBwd 等递推算子单 case 可达 14s)")
    shim_state = (
        "real torch_npu found, shim no-op"
        if has_torch_npu
        else "shim injected (no torch_npu)"
    )
    ga_state = (
        "not used (flops-only)" if args.flops_only
        else "on" if args.enable_gemm_ga
        else "off, tiling=auto-dtype-fractal"
    )
    metric_state = (
        "flops-only" if args.flops_only
        else "latency+flops" if args.collect_flops
        else "latency"
    )
    _log(f"[golden] strict={args.strict} | accelerator={args.accelerator} "
         f"| metrics={metric_state} | gemm-ga={ga_state} "
         f"| loop-handling={args.loop_handling} "
         f"| aiv-mte23-parallel={args.aiv_mte23_parallel} "
         f"| npu-shim=auto ({shim_state}) | seed=0")
    _log(
        f"[golden] filters: skip_contains={args.skip_contains or '<none>'} "
        f"| skip_roofline={args.skip_roofline} "
        f"| operator_timeout={args.operator_timeout or 'off'}s"
    )
    if args.cases > 0:
        _log(f"[golden] 每算子前 {args.cases} 个 case (start={args.start_case})")
    if args.case_list:
        _log(f"[golden] 精确 case 集合: {args.case_list}")

    out_stem = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_stem)), exist_ok=True)
    all_records = []
    summary_rows = []
    total_models = len(models)
    with open(f"{out_stem}.jsonl", "w", encoding="utf-8") as out_f:
        for i, (level, stem, py_path, json_path) in enumerate(models, 1):
            records, stats = run_golden_cases(level, stem, py_path, json_path, torch, args, out_f)
            all_records.extend(records)
            summary_rows.append(summarize_golden(level, stem, records))
            # JSONL 已逐 case fsync；CSV 每完成一个算子做一次可读检查点。
            write_case_detail_csv(all_records, f"{out_stem}_cases.partial.csv")
            write_golden_summary_csv(summary_rows, f"{out_stem}_summary.partial.csv")
            _log(f"[golden] {i}/{total_models} {level}/{stem}: ok={stats['ok']} "
                 f"err={stats['err']} skip={stats['skipped']} "
                 f"timeout={stats.get('timed_out', False)} / selected={stats['selected']}")

    write_case_detail_csv(all_records, f"{out_stem}_cases.csv")
    write_golden_summary_csv(summary_rows, f"{out_stem}_summary.csv")
    _log(f"[golden] complete: {len(all_records)} cases -> "
         f"{out_stem}.jsonl / _cases.csv / _summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
