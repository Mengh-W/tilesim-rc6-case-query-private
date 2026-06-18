import logging
import os
import sys

_LOGGING_INITIALIZED = False

_PROJECT_MARKERS = (".git", "pyproject.toml", "setup.py", "setup.cfg")
_MAX_WALK_UP = 20


def _resolve_log_dir() -> str:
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
    env = os.environ.get("TILESIM_LOG_FILE")
    if env:
        return env
    return os.path.join(_resolve_log_dir(), "run.log")


def init_logging(level: int = logging.INFO) -> None:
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
