from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[1]
DESKTOP = Path.home() / "Desktop"
CSV_PATH = DESKTOP / "a5_aic_microbench_sweep" / "a5_aic_microbench_sweep.csv"
OUT_DIR = ROOT / "output" / "a5_bandwidth_prelim" / "fit_aic_microbench"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Point:
    case_name: str
    path: str
    cores: float
    data_size: float
    observed_gbps: float
    time_us: float
    weight: float


def _read_points() -> list[Point]:
    points: list[Point] = []
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["confidence"] != "high":
                continue
            time_us = float(row["time_us"])
            # Sub-0.5us samples are useful for shape but too close to trace
            # timing granularity, so they get a reduced fit weight.
            weight = max(0.25, min(1.0, time_us / 0.5))
            points.append(
                Point(
                    case_name=row["case_name"],
                    path=row["path"],
                    cores=float(row["observed_non_empty_core_count"]),
                    data_size=float(row["data_size_per_core_bytes"]),
                    observed_gbps=float(row["effective_bw_bytes_per_us"]) / 1000.0,
                    time_us=time_us,
                    weight=weight,
                )
            )
    return points


def _predict_gbps(point: Point, params: np.ndarray) -> float:
    b0, alpha, d0, beta = params
    data_term = 1.0 + (d0 / point.data_size) ** beta
    per_core = b0 / ((point.cores**alpha) * data_term)
    return per_core * point.cores


def _fit_path(points: list[Point]) -> dict[str, Any]:
    data_sizes = [point.data_size for point in points]
    observed = [point.observed_gbps for point in points]
    max_obs = max(observed)
    max_size = max(data_sizes)

    def residual(params: np.ndarray) -> np.ndarray:
        pred = np.array([_predict_gbps(point, params) for point in points])
        obs = np.array(observed)
        weights = np.array([point.weight for point in points])
        return weights * (np.log(pred) - np.log(obs))

    bounds = (
        np.array([1e-6, 0.0, 1e-6, 0.1]),
        np.array([max(max_obs * 100.0, 1.0), 2.0, max_size * 1024.0, 4.0]),
    )
    initials = []
    for alpha in (0.0, 0.5, 1.0):
        for beta in (0.5, 1.0, 1.5, 2.0):
            for d0_ratio in (0.1, 1.0, 4.0, 16.0):
                initials.append(
                    np.array(
                        [
                            max_obs,
                            alpha,
                            max(1.0, min(max_size * d0_ratio, bounds[1][2] * 0.5)),
                            beta,
                        ]
                    )
                )

    best = None
    for initial in initials:
        result = least_squares(
            residual,
            np.minimum(np.maximum(initial, bounds[0]), bounds[1]),
            bounds=bounds,
            loss="soft_l1",
            f_scale=0.25,
            max_nfev=20000,
        )
        score = float(np.mean(np.abs(residual(result.x))))
        if best is None or score < best[0]:
            best = (score, result)

    assert best is not None
    params = best[1].x
    rows = []
    ratios = []
    for point in points:
        pred = _predict_gbps(point, params)
        ratio = pred / point.observed_gbps
        ratios.append(ratio)
        rows.append(
            {
                "case_name": point.case_name,
                "path": point.path,
                "cores": int(point.cores),
                "data_size_per_core_bytes": int(point.data_size),
                "time_us": point.time_us,
                "weight": point.weight,
                "observed_gbps": point.observed_gbps,
                "predicted_gbps": pred,
                "ratio": ratio,
                "abs_ratio_error": abs(ratio - 1.0),
            }
        )

    return {
        "params": {
            "model": "percore_inverse_power_saturation_v1",
            "b0_gbps_per_core": float(params[0]),
            "core_alpha": float(params[1]),
            "d0_bytes": float(params[2]),
            "data_beta": float(params[3]),
        },
        "metrics": {
            "rows": len(points),
            "mean_abs_ratio_error": float(np.mean(np.abs(np.array(ratios) - 1.0))),
            "max_abs_ratio_error": float(np.max(np.abs(np.array(ratios) - 1.0))),
            "rmse_log": float(math.sqrt(np.mean(np.log(np.array(ratios)) ** 2))),
            "short_time_rows": sum(point.time_us < 0.5 for point in points),
        },
        "rows": rows,
    }


def main() -> None:
    grouped: dict[str, list[Point]] = defaultdict(list)
    for point in _read_points():
        grouped[point.path].append(point)

    fitted = {path: _fit_path(points) for path, points in sorted(grouped.items())}

    with (OUT_DIR / "aic_microbench_fit.json").open("w", encoding="utf-8") as file:
        json.dump(fitted, file, indent=2)

    with (OUT_DIR / "aic_microbench_fit_rows.csv").open("w", encoding="utf-8", newline="") as file:
        fieldnames = [
            "case_name",
            "path",
            "cores",
            "data_size_per_core_bytes",
            "time_us",
            "weight",
            "observed_gbps",
            "predicted_gbps",
            "ratio",
            "abs_ratio_error",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for item in fitted.values():
            writer.writerows(item["rows"])

    lines = ["# A5 AIC Microbench Bandwidth Fit", ""]
    lines.append("| Path | Rows | Short-time rows | B0 GB/s/core | alpha | D0 bytes | beta | Mean abs err | Max abs err |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for path, item in fitted.items():
        params = item["params"]
        metrics = item["metrics"]
        lines.append(
            "| {path} | {rows} | {short} | {b0:.6f} | {alpha:.6f} | {d0:.3f} | {beta:.6f} | {mae:.6f} | {maxe:.6f} |".format(
                path=path,
                rows=metrics["rows"],
                short=metrics["short_time_rows"],
                b0=params["b0_gbps_per_core"],
                alpha=params["core_alpha"],
                d0=params["d0_bytes"],
                beta=params["data_beta"],
                mae=metrics["mean_abs_ratio_error"],
                maxe=metrics["max_abs_ratio_error"],
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- Fit target is aggregate GB/s from `effective_bw_bytes_per_us / 1000`.",
            "- Points with `time_us < 0.5` are down-weighted, not discarded.",
            "- Parameters are fitted per physical path; no operator-level latency targets are used here.",
        ]
    )
    (OUT_DIR / "aic_microbench_fit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({path: item["params"] for path, item in fitted.items()}, indent=2))


if __name__ == "__main__":
    main()
