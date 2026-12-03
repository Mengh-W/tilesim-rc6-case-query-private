# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from pathlib import Path

# Project root: this file lives at core/common/output_path.py → 3 levels up.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_OUTPUT_ROOT = _PROJECT_ROOT / "output"


def get_output_root() -> Path:
    """获取output root相关内容。"""
    return _OUTPUT_ROOT


def get_op_output_path(op_name: str, filename: str) -> Path:
    """获取op output path相关内容。"""
    path = _OUTPUT_ROOT / op_name / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_report_path(filename: str) -> Path:
    """获取report path相关内容。"""
    path = _OUTPUT_ROOT / "reports" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
