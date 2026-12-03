#!/usr/bin/env python3
"""Fit the 910 timing profiles against a previous TileSim three-stage configuration.

--baseline-dir and --output-dir both use the core/config/arc_config layout.
The microbenchmark's requested transfer sizes define the fitting grid. A second
comparison uses distinct actual transfer sizes after the driver's FIX rounding.
Both comparisons use the old model's predicted times as their reference.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
import yaml


# Size grid, limits, and FIX geometry follow KayWang12138/micro-benchmark
# commit 1a8e8142, under ascend_a2a3_microbench (gen_spec_bandwidth.py,
# config/{instructions,platform}.yaml and collect/driver.py).
MAX_BYTES = {
    "copy_gm_to_ubuf": 131072, "copy_ubuf_to_gm": 262144, "copy_ubuf_to_ubuf": 98304,
    "copy_cbuf_to_gm": 245760, "copy_gm_to_cbuf": 245760,
    "load_gm_to_ca": 65536, "load_gm_to_cb": 65536,
    "load_cbuf_to_ca": 65536, "load_cbuf_to_cb": 65536,
    "copy_matrix_cc_to_gm": 65536, "copy_matrix_cc_to_cbuf": 65536,
}
# In a capped fit, slope_fraction = aggregate peak / (N * local peak).
# Fractions below one let the fixed overhead die out before the old plateau.
SLOPE_FRACTIONS = (1, .875, .75, .625, .5, .375, .25, .125, .0625)
# Optional exponential delay: zero selects a constant startup. All scales in bytes.
RISE_SCALES = (0, 16, 64, 256, 1024, 4096, 16384, 65536)
# Each additional scalar must reduce RMS relative time error by one percentage point.
EXTRA_PARAMETER_PENALTY = .01


def sample_sizes(instruction):
    limit = MAX_BYTES[instruction]
    # gen_spec_bandwidth.py builds the same grid, restricted by the instruction's
    # request filter (256 B COPY beat, 512 B load beat, or 16 KiB minimum FIX).
    grid = np.concatenate((np.arange(32, 4097, 32), np.arange(4352, 65537, 256),
                           np.arange(69632, limit + 1, 4096)))
    grid = grid[grid <= limit]
    if instruction.startswith("load_"):
        grid = grid[grid % 512 == 0]
    elif instruction.startswith("copy_matrix"):
        grid = grid[grid >= 16384]
    else:
        grid = grid[grid % 256 == 0]
    held = np.arange(len(grid)) % 3 == 1
    # Two observations per retained requested size, plus one per unique
    # rounded log-grid byte size to constrain extrapolation down to 1 B.
    log_grid = np.unique(np.geomspace(1, limit, 192).round().astype(int))
    training = np.concatenate((np.setdiff1d(log_grid, grid[held]), grid[~held], grid[~held]))
    return training, grid, grid[held]


def distinct_transfer_sizes(instruction, requested):
    if not instruction.startswith("copy_matrix_cc_to_"):
        return requested
    # The default FIX sweep issues square FP32 matrices. Its driver rounds
    # the side to an integer, aligns up to 16, and caps each side at 128.
    side = np.rint(np.sqrt(requested / 4)).astype(int)
    side = np.clip((side + 15) // 16 * 16, 16, 128)
    return np.unique(4 * side**2)


def original_time_ns(sizes, cores, row):
    peak = row["vmax_gbps"]
    small = np.maximum(row["linear_slope"] * sizes - row.get("stage1_q", 0.0) * sizes**2, 1e-9)
    hill = peak / (1 + (row["k_bytes"] / sizes) ** row["hill_n"])
    total_gbps = np.where(sizes <= row["t1_bytes"], small,
                          np.where(sizes >= row["t2_knee_bytes"], peak, hill))
    return cores * sizes / total_gbps


def fitted_time_ns(sizes, params):
    timing = params["latency_floor_ns"] + sizes / params["local_peak_GBs"]
    if "latency_rise_ns" in params:
        timing += params["latency_rise_ns"] * -np.expm1(-sizes / params["latency_scale_bytes"])
    if "shared_peak_GBs" in params:
        timing = np.maximum(timing, sizes / params["shared_peak_GBs"])
    return timing


def fit_row(sizes, times, peak):
    """Hold the old asymptotic per-core peak fixed in every candidate."""
    plateau_time = sizes / peak
    best_score = math.inf
    simple = None
    best = None
    for fraction in SLOPE_FRACTIONS:
        local_time = fraction * plateau_time
        target = 1 - local_time / times
        for scale in RISE_SCALES:
            basis = [np.ones_like(sizes)]
            if scale:
                basis.append(-np.expm1(-sizes / scale))
            # Nonnegative regression on relative time errors. When the plateau
            # takes over, that coordinate no longer constrains the delay branch.
            design = np.stack(basis, axis=1) / times[:, None]
            active = np.ones(len(sizes), dtype=bool)
            for _ in range(7):  # bounded active-set refinement
                if active.sum() < len(basis):
                    break
                coeff, _ = nnls(design[active], target[active])
                coeff[0] = max(coeff[0], 1e-9)  # strictly positive model floor, ns
                local_fit = local_time + (design @ coeff) * times
                total_fit = np.maximum(local_fit, plateau_time)
                params = {"local_peak_GBs": peak / fraction, "latency_floor_ns": coeff[0]}
                if fraction != 1:
                    params["shared_peak_GBs"] = peak
                if scale and coeff[1] > 1e-7:  # ns; discard numerical zero
                    params.update(latency_rise_ns=coeff[1], latency_scale_bytes=scale)
                if fraction == 1 and not scale:
                    simple = params
                rms = math.sqrt(np.mean((total_fit / times - 1) ** 2))
                score = rms + EXTRA_PARAMETER_PENALTY * (len(params) - 2)
                if score < best_score:
                    best_score, best = score, params
                next_active = local_fit >= plateau_time
                if np.array_equal(next_active, active):
                    break
                active = next_active
    return {k: float(f"{v:.12g}") for k, v in best.items()}, simple


def refit(config):
    result = {"model": "percore_latency_shared_ceiling_v1", "paths": {}}
    comparisons = []
    for route, path in config["paths"].items():
        if path.get("model", config.get("model")) != "percore_three_stage_v1":
            raise ValueError(f"{route}: expected a three-stage source profile")
        instruction = path["source_intrinsic"]
        training, grid, held = sample_sizes(instruction)
        actual = distinct_transfer_sizes(instruction, grid)
        fitted_rows = {}
        result["paths"][route] = {
            "source_intrinsic": path["source_intrinsic"], "scenario": path["scenario"],
            "core_count_policy": "nearest_aggregate", "per_core": fitted_rows,
        }
        for key, row in path["per_core"].items():
            cores = int(key)
            baseline = original_time_ns(training, cores, row)
            params, fixed = fit_row(training, baseline, row["vmax_gbps"] / cores)
            fitted_rows[key] = params
            for group, sizes in (("requested_grid", grid), ("withheld_requested_grid", held),
                                 ("distinct_actual_grid", actual),
                                 ("small_1_to_255_B", np.arange(1, 256))):
                old = original_time_ns(sizes, cores, row)
                new = fitted_time_ns(sizes, params)
                simple = fitted_time_ns(sizes, fixed)
                comparisons.append((group, route, cores, sizes, old, new, simple))
    return result, comparisons


def summarize(comparisons):
    summary = {}
    for group in sorted({row[0] for row in comparisons}):
        combined_errors, simple_errors = [], []
        largest = {"abs_relative_pct": -1}
        for label, path, cores, sizes, old, new, simple in comparisons:
            if label != group:
                continue
            errors = np.abs(new / old - 1) * 100
            combined_errors.append(errors)
            simple_errors.append(np.abs(simple / old - 1) * 100)
            i = np.argmax(errors)
            if errors[i] > largest["abs_relative_pct"]:
                largest = dict(abs_relative_pct=errors[i], path=path, cores=cores,
                               bytes_per_core=int(sizes[i]), old_ns=old[i], new_ns=new[i])
        values = np.concatenate(combined_errors)
        summary[group] = dict(count=len(values), mean_abs_relative_pct=np.mean(values),
                              p95_abs_relative_pct=np.percentile(values, 95), worst=largest,
                              fixed_startup_only_mean_abs_relative_pct=np.mean(np.concatenate(simple_errors)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", required=True, type=Path,
                        help="old checkout's core/config/arc_config containing 910B1 and 910B3")
    parser.add_argument("--output-dir", required=True, type=Path, help="output profiles and fit_summary.json")
    args = parser.parse_args()
    if args.baseline_dir.resolve() == args.output_dir.resolve():
        parser.error("choose a different output directory to preserve the source profiles")
    report = {}
    for arch in ("910B1", "910B3"):
        relative = Path(arch) / f"bandwidth_{arch}.yaml"
        source = (args.baseline_dir / relative).read_text(encoding="utf-8")
        digest = hashlib.sha256(source.encode()).hexdigest()
        fitted, comparisons = refit(yaml.safe_load(source)["bandwidth"])
        report[arch] = {"source_sha256_lf": digest, **summarize(comparisons)}
        path = args.output_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (f"# Ascend {arch}: fitted to the previous three-stage model's predicted completion times.\n"
                  f"# Source bandwidth YAML SHA-256 (LF): {digest}\n"
                  "# Per-core GB/s and ns; nearest-row selection preserves the calibrated aggregate rate.\n"
                  "# The fitted per-core rate tends to the original row peak at large payloads.\n")
        path.write_text(header + yaml.safe_dump({"bandwidth": fitted}, sort_keys=False),
                        encoding="utf-8", newline="\n")
    output = json.dumps(report, indent=2)
    (args.output_dir / "fit_summary.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
