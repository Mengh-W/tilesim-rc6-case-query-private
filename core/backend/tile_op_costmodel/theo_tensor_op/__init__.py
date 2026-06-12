# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Theoretical tensor op costmodels."""

import importlib
import pkgutil

for m in pkgutil.iter_modules(__path__):
    if not m.ispkg:
        importlib.import_module(f"{__name__}.{m.name}")
