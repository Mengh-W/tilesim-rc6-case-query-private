# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""TileSim 日志配置。

master 版（init_logging：env 覆盖 + 项目根标记上溯 + 异常兜底）与
dev_zzh 版（configure_logging/get_logger/LOG_FILE_PATH 兼容接口）融合。
"""
import logging
import os
import sys

_LOGGING_INITIALIZED = False

_PROJECT_MARKERS = (".git", "pyproject.toml", "setup.py", "setup.cfg")
_MAX_WALK_UP = 20


def _resolve_log_dir() -> str:
    """解析log dir相关内容。"""
    cwd = os.path.abspath(os.getcwd())
    cur = cwd
    for _ in range(_MAX_WALK_UP):
        if any(os.path.isfile(os.path.join(cur, m)) or os.path.isdir(os.path.join(cur, m))
               for m in _PROJECT_MARKERS):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return cwd


def _resolve_log_path() -> str:
    """解析log path相关内容。"""
    env = os.environ.get("TILESIM_LOG_FILE")
    if env:
        return env
    return os.path.join(_resolve_log_dir(), "run.log")


LOG_FILE_PATH = _resolve_log_path()


def init_logging(level: int = logging.INFO) -> None:
    """初始化logging相关内容。"""
    global _LOGGING_INITIALIZED
    if _LOGGING_INITIALIZED:
        return
    _LOGGING_INITIALIZED = True

    root = logging.getLogger()
    root.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler(stream=sys.stderr)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    try:
        fh = logging.FileHandler(_resolve_log_path(), mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass


def configure_logging(level: int = logging.INFO, log_file: str | None = None):
    """dev_zzh 兼容接口：转发到 init_logging。

    log_file 参数仅作兼容保留；实际路径由 TILESIM_LOG_FILE / 项目根解析。
    """
    init_logging(level)


def get_logger(name: str) -> logging.Logger:
    """获取logger相关内容。"""
    init_logging()
    return logging.getLogger(name)


init_logging()
