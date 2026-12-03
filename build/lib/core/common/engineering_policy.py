"""Load packaged engineering defaults, independently of API and working directory."""
from importlib.resources import files
import yaml


def load_engineering_policy():
    path = files("core").joinpath("config/engineering.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    def keys(value, expected, location):
        if not isinstance(value, dict) or set(value) != set(expected):
            raise ValueError(f"Invalid engineering policy fields at {location}: expected {sorted(expected)}")
    policy = data
    keys(policy, {"copy_overlap", "strict_costmodel_status", "l2_cache"}, "root")
    keys(policy["l2_cache"], {"model", "shared_mode", "shared_max_steps", "shared_max_seconds",
                             "shared_max_intervals", "shared_max_spool_bytes", "on_unsupported"}, "l2_cache")
    for value in (policy["copy_overlap"], policy["strict_costmodel_status"]):
        if type(value) is not bool:
            raise TypeError("Engineering diagnostic/overlap defaults must be bool")
    return policy
