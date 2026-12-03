# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

"""提供 op_registry 相关实现。"""
from typing import Dict, Callable, Optional, Union

from core.common.entity import OpType, BackendType


class OpRegistry:
    """处理 `OpRegistry` 的职责。"""
    def __init__(self):
        """初始化实例。"""
        self._mapping: Dict[OpType, Dict[BackendType, Callable]] = {}

    def register(self, op_types: OpType | list[OpType], backend: Union[BackendType, str] = BackendType.THEO):
        """
        装饰器：注册 OpType + backend 到对应Op类
        """
        if isinstance(backend, str):
            backend = BackendType.from_str(backend)

        def decorator(func_or_cls: Callable) -> Callable:
            """处理 `decorator` 的职责。"""
            if not isinstance(op_types, list):
                op_type_list = [op_types]
            else:
                op_type_list = op_types

            for op_type in op_type_list:
                if op_type not in self._mapping:
                    self._mapping[op_type] = {}
                self._mapping[op_type][backend] = func_or_cls
            return func_or_cls

        return decorator

    def get_handler(self, op_type: OpType, backend: BackendType = BackendType.THEO) -> Optional[Callable]:
        """
        给定OpType+backend，获取算子costmodel函数
        """
        if op_type not in self._mapping:
            raise ValueError(f"不支持的算子类型：{op_type}")
        ret = self._mapping[op_type].get(backend)
        if ret is None:
            raise ValueError(f"{op_type}找不到对应的CostModel后端：{backend}")
        return ret

    def get_all_mappings(self) -> Dict[OpType, Dict[BackendType, Callable]]:
        """获取所有注册的映射"""
        return dict(self._mapping)

    @classmethod
    def register_modules(cls):
        """注册modules相关内容。"""
        import importlib
        import pkgutil

        for root_pkg in ("ops.eng", "ops.theo"):
            cls._auto_import_tree(root_pkg)

    @staticmethod
    def _auto_import_tree(package_name: str):
        """处理 `_auto_import_tree` 的职责。"""
        import importlib
        import pkgutil

        try:
            package = importlib.import_module(package_name)
        except ImportError:
            return

        if not hasattr(package, "__path__"):
            return

        for _, module_name, is_pkg in pkgutil.iter_modules(package.__path__):
            if module_name.startswith("_"):
                continue
            full_name = f"{package_name}.{module_name}"
            try:
                if is_pkg:
                    OpRegistry._auto_import_tree(full_name)
                else:
                    importlib.import_module(full_name)
            except ImportError:
                # Skip modules that fail to import (e.g., due to missing optional deps)
                continue


def init_registry():
    """初始化registry相关内容。"""
    OpRegistry.register_modules()


op_registry = OpRegistry()
