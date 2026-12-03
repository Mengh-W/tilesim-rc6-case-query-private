"""Marginal training-support checks for the frozen Fusion model."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Any

TRAINING_SUPPORT_SHA256 = "f4a6dd366d94bf4b2ccf225df878bc0812835539b33e291687d0c8c46d9df0c4"


@lru_cache(maxsize=1)
def load_training_support() -> dict[str, Any]:
    path = Path(__file__).resolve().parent / "model" / "training_support.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TRAINING_SUPPORT_SHA256:
        raise RuntimeError("Bundled Computer-Comm-Fuse-Model training-support profile hash mismatch")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile.get("schema_version") != 1 or profile.get("split_used") != "train":
        raise RuntimeError("Unsupported Computer-Comm-Fuse-Model training-support profile schema")
    if profile.get("training_cases_total") != 242:
        raise RuntimeError("Unexpected Computer-Comm-Fuse-Model training-support case count")
    return profile


def assess_training_support(metadata: dict[str, Any]) -> dict[str, Any]:
    """Check per-domain marginal ranges/categories; never blocks inference.

    An in-range result is not a joint-distribution support test and is not an
    accuracy guarantee. Values missing from model metadata (notably V2 E) are
    intentionally skipped because they are not model inputs.
    """
    profile = load_training_support()
    domain = str(metadata.get("domain", ""))
    domain_profile = profile["domains"].get(domain)
    if domain_profile is None:
        raise ValueError(f"No training-support profile for Computer-Comm-Fuse-Model domain {domain!r}")

    out_of_range: list[dict[str, Any]] = []
    numeric_checked = 0
    categorical_checked = 0

    for name, bounds in domain_profile.get("numeric_ranges", {}).items():
        raw = metadata.get(name)
        if raw is None or (
            isinstance(raw, str)
            and raw.strip().lower() in {"", "none", "nan", "unknown"}
        ):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"Computer-Comm-Fuse-Model training-support field {name} is not numeric: {raw!r}") from None
        if not math.isfinite(value):
            raise ValueError(f"Computer-Comm-Fuse-Model training-support field {name} must be finite")
        numeric_checked += 1
        minimum = float(bounds["min"])
        maximum = float(bounds["max"])
        if value < minimum or value > maximum:
            out_of_range.append({
                "feature": name,
                "value": value,
                "train_min": minimum,
                "train_max": maximum,
                "reason": "outside_training_min_max",
            })

    for name, allowed_values in domain_profile.get("categorical_values", {}).items():
        raw = metadata.get(name)
        if raw is None:
            continue
        categorical_checked += 1
        value = str(raw)
        if value not in allowed_values:
            out_of_range.append({
                "feature": name,
                "value": value,
                "train_values": allowed_values,
                "reason": "unseen_training_category",
            })

    out_of_range.sort(key=lambda item: item["feature"])
    return {
        "status": "MARGINAL_OOD" if out_of_range else "MARGINAL_IN_RANGE",
        "method": "per_domain_training_split_univariate_min_max_and_category_membership",
        "training_split": profile["split_used"],
        "training_cases": domain_profile["training_cases"],
        "numeric_fields_checked": numeric_checked,
        "categorical_fields_checked": categorical_checked,
        "out_of_range_features": out_of_range,
        "accuracy_guaranteed": False,
        "limitations": (
            "Marginal bounds do not detect joint-distribution OOD; MARGINAL_IN_RANGE "
            "is not a prediction-accuracy guarantee."
        ),
        "support_profile_sha256": TRAINING_SUPPORT_SHA256,
        "source_metadata_sha256": profile["source_metadata_sha256"],
    }
