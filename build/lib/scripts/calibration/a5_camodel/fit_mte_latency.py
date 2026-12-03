#!/usr/bin/env python3
"""Fit A5 CAModel MTE packet latency from msprof simulator artifacts."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


TARGET_PIPE = {
    "gm_to_ub": "MTE2",
    "ub_to_gm": "MTE3",
}


def _read_cases(root: Path) -> dict[str, dict]:
    cases_tsv = root / "cases.tsv"
    cases = {}
    with cases_tsv.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            case_id = f"{row['op']}_{row['tile_bytes']}B_rep{row['repeats']}"
            cases[case_id] = row
    return cases


def _latest_opprof(case_dir: Path) -> Path | None:
    opprofs = sorted(case_dir.glob("OPPROF_*"))
    return opprofs[-1] if opprofs else None


def _target_pipe_time_us(case_dir: Path, target_pipe: str) -> tuple[float, int]:
    latest = _latest_opprof(case_dir)
    if latest is None:
        return 0.0, 0
    total_us = 0.0
    rows = 0
    for csv_path in (latest / "simulator").glob("core*.*/*_instr_exe.csv"):
        with csv_path.open(errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("pipe") != target_pipe or not row.get("instr"):
                    continue
                rows += 1
                total_us += float(row.get("running_time(us)") or 0.0)
    return total_us, rows


def _fit_linear(points: list[tuple[int, float]]) -> dict:
    """Fit y = setup_us + slope_us_per_byte * bytes."""
    if len(points) < 2:
        raise ValueError("need at least two points to fit")
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0:
        raise ValueError("all tile sizes are equal")
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
    setup = y_mean - slope * x_mean
    if slope <= 0:
        slope = min(y / x for x, y in points if x > 0)
    # B/us -> GB/s where GB follows the rest of TileSim bandwidth configs.
    bw_gbps = (1.0 / slope) / (1024 * 1024 * 1024 / 1e6)
    preds = [(x, setup + slope * x) for x, _ in points]
    mae = sum(abs(pred - y) for (x, y), (_, pred) in zip(points, preds)) / len(points)
    return {
        "setup_us": setup,
        "slope_us_per_byte": slope,
        "bandwidth_GBps": bw_gbps,
        "mae_us": mae,
    }


def fit(root: Path) -> dict:
    cases = _read_cases(root)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for case_id, meta in cases.items():
        op = meta["op"]
        case_dir = root / case_id
        target_pipe = TARGET_PIPE[op]
        pipe_time, target_rows = _target_pipe_time_us(case_dir, target_pipe)
        repeats = int(meta["repeats"])
        tile_bytes = int(meta["tile_bytes"])
        grouped[op].append(
            {
                "case": case_id,
                "tile_bytes": tile_bytes,
                "repeats": repeats,
                "target_pipe": target_pipe,
                "target_rows": target_rows,
                "target_time_us": pipe_time,
                "time_per_packet_us": pipe_time / repeats if repeats else 0.0,
            }
        )

    result = {}
    for op, rows in grouped.items():
        points = [(row["tile_bytes"], row["time_per_packet_us"]) for row in rows if row["target_rows"] > 0]
        result[op] = {
            "fit": _fit_linear(points),
            "points": sorted(rows, key=lambda item: (item["tile_bytes"], item["repeats"])),
        }
    return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <sweep_root>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    result = fit(root)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
