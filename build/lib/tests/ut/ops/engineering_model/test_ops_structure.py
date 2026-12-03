from __future__ import annotations
import pytest

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
ENG_ROOT = REPO_ROOT / "ops" / "eng"
THEO_ROOT = REPO_ROOT / "ops" / "theo"
EXPECTED_ENG_BUCKETS = ("common", "a2a3", "a2a3_ascend_c", "a5")
EXPECTED_THEO_BUCKETS = ("common",)
# `adaptors/` is a category directory (containing IR adaptors such as hivm/
# and ttir/), not a single operator directory. Skip it during operator-level
# structural checks.
NON_OP_DIRS = {"adaptors"}


def _has_non_cache_files(directory: Path) -> bool:
    # Git does not track empty directories or __pycache__. Both can remain
    # after switching branches, including below former kernel subdirectories.
    return any(
        entry.is_file() or (entry.is_dir() and _has_non_cache_files(entry))
        for entry in directory.iterdir()
        if entry.name != "__pycache__"
    )


def _iter_op_dirs(root: Path):
    for bucket in sorted(root.iterdir()):
        if not bucket.is_dir() or bucket.name.startswith("_") or bucket.name == "__pycache__":
            continue
        # Registered PyTorch wrappers live at theo/<op>/, while DSL
        # operators retain theo/common/<op>/ (see pytorch_theoretical_api_alignment).
        if bucket.name not in EXPECTED_THEO_BUCKETS:
            if _has_non_cache_files(bucket):
                yield "", bucket
            continue
        for op_dir in sorted(bucket.iterdir()):
            if not op_dir.is_dir() or op_dir.name.startswith("_") or op_dir.name == "__pycache__":
                continue
            if op_dir.name in NON_OP_DIRS:
                continue
            if not _has_non_cache_files(op_dir):
                continue
            yield bucket.name, op_dir


def _iter_eng_op_dirs():
    for op_dir in sorted(ENG_ROOT.iterdir()):
        if not op_dir.is_dir() or op_dir.name.startswith("_") or not _has_non_cache_files(op_dir):
            continue
        if op_dir.name == "adaptors":
            yield from (
                path for path in sorted(op_dir.iterdir())
                if path.is_dir() and not path.name.startswith("_") and _has_non_cache_files(path)
            )
        else:
            yield op_dir


def _iter_eng_implementations():
    for op_dir in _iter_eng_op_dirs():
        for arch_dir in sorted(op_dir.iterdir()):
            if arch_dir.is_dir() and not arch_dir.name.startswith("_") and _has_non_cache_files(arch_dir):
                yield op_dir.relative_to(ENG_ROOT).as_posix(), arch_dir


def test_eng_operator_wrappers_do_not_embed_dsl_kernels():
    """注册入口和实现类都从 dsl.py 导入 kernel。"""
    forbidden = ("@T.prim_func", "T.define_symbol", "from core.frontend.dsl import T")
    offenders: list[str] = []
    for operator_py in ENG_ROOT.rglob("operator.py"):
        text = operator_py.read_text(encoding="utf-8")
        if any(marker in text for marker in forbidden):
            offenders.append(str(operator_py.parent.relative_to(REPO_ROOT)))
    assert offenders == [], f"注册入口或实现类内联了 DSL kernel: {offenders}"


def test_eng_operator_dirs_have_required_files():
    """架构目录提供 operator.py 和包导出。"""
    missing: list[str] = []
    for op_name, op_dir in _iter_eng_implementations():
        for required in ("operator.py", "__init__.py"):
            if not (op_dir / required).exists():
                missing.append(str(op_dir.relative_to(REPO_ROOT) / required))
        for required in ("__init__.py",):
            if not (ENG_ROOT / op_name / required).is_file():
                missing.append(f"ops/eng/{op_name}/{required}")
    assert missing == [], f"缺少必需文件: {missing}"


def test_theo_operator_dirs_have_required_files():
    """每个 theo 算子目录至少有 operator.py 和 __init__.py。"""
    missing: list[str] = []
    for bucket, op_dir in _iter_op_dirs(THEO_ROOT):
        for required in ("operator.py", "__init__.py"):
            if not (op_dir / required).exists():
                missing.append(str(op_dir.relative_to(REPO_ROOT) / required))
    assert missing == [], f"缺少必需文件: {missing}"


@pytest.mark.parametrize("root_name", ["ENG_ROOT", "THEO_ROOT"])
def test_required_files_ignore_cache_only_residue(tmp_path, monkeypatch, root_name):
    root = tmp_path / "ops"
    cache = root / "common" / "removed_op" / "kernels" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "kernel.cpython-311.pyc").write_bytes(b"cached")
    (root / "common" / "empty_op").mkdir()
    valid = root / ("valid_op/common" if root_name == "ENG_ROOT" else "common/valid_op")
    valid.mkdir(parents=True)
    if root_name == "ENG_ROOT":
        (valid.parent / "__init__.py").touch()
    for filename in ("operator.py", "__init__.py"):
        (valid / filename).touch()
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    monkeypatch.setitem(globals(), root_name, root)
    iterator = _iter_eng_implementations() if root_name == "ENG_ROOT" else _iter_op_dirs(root)
    assert list(iterator) == [("valid_op" if root_name == "ENG_ROOT" else "common", valid)]
    check = (test_eng_operator_dirs_have_required_files if root_name == "ENG_ROOT"
             else test_theo_operator_dirs_have_required_files)
    check()


@pytest.mark.parametrize("root_name", ["ENG_ROOT", "THEO_ROOT"])
@pytest.mark.parametrize("remaining_file", ["operator.py", "__init__.py", "kernels/kernel.py", "README.md"])
def test_required_files_still_reject_incomplete_operators(tmp_path, monkeypatch, root_name, remaining_file):
    root = tmp_path / "ops"
    op_dir = root / ("incomplete_op/common" if root_name == "ENG_ROOT" else "common/incomplete_op")
    source = op_dir / remaining_file
    source.parent.mkdir(parents=True)
    source.touch()
    cache = op_dir / "__pycache__"
    cache.mkdir()
    (cache / "operator.cpython-311.pyc").write_bytes(b"cached")
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    monkeypatch.setitem(globals(), root_name, root)
    check = (test_eng_operator_dirs_have_required_files if root_name == "ENG_ROOT"
             else test_theo_operator_dirs_have_required_files)
    with pytest.raises(AssertionError, match="缺少必需文件"):
        check()


def test_eng_buckets_match_expected_layout():
    """eng/<算子名>/<架构>/ 包含注册入口和具体实现。"""
    for arch in EXPECTED_ENG_BUCKETS:
        assert not (ENG_ROOT / arch).exists() or not _has_non_cache_files(ENG_ROOT / arch), f"旧架构目录仍然存在: {arch}"
    implementations = list(_iter_eng_implementations())
    assert implementations
    assert {path.name for _, path in implementations} == set(EXPECTED_ENG_BUCKETS)
    for op_dir in _iter_eng_op_dirs():
        assert (op_dir / "__init__.py").is_file()
        assert any(path.parent == op_dir for _, path in implementations), op_dir


def test_eng_ir_adaptors_are_grouped_separately():
    assert (ENG_ROOT / "adaptors" / "__init__.py").is_file()
    for name in ("hivm", "ttir"):
        assert not (ENG_ROOT / name).exists()
        assert (ENG_ROOT / "adaptors" / name / "common" / "operator.py").is_file()


@pytest.mark.parametrize("op_name", ["ffn", "flash_attention", "layer_norm_v4", "quant_lightning_indexer"])
def test_ascend_c_operators_live_in_separate_architecture_bucket(op_name):
    assert (ENG_ROOT / op_name / "a2a3_ascend_c" / "operator.py").is_file()
    assert not (ENG_ROOT / op_name / "a2a3").exists()


def test_eng_registry_discovery_in_fresh_process():
    """Verify discovery without test-module imports pre-registering the operators."""
    import subprocess
    import sys

    script = """
from importlib import import_module
from core.common.entity import BackendType, OpType
from core.common.op_registry import init_registry, op_registry

init_registry()
expected = {
    OpType.Add: 'ops.eng.add.a2a3.operator',
    OpType.MatMul: 'ops.eng.matmul_l0.operator',
    OpType.RmsNorm: 'ops.eng.rms_norm.operator',
    OpType.MoeGatingTopK: 'ops.eng.moe_gating_topk.operator',
    OpType.Swiglu: 'ops.eng.swi_glu.a5.operator',
    OpType.FfnAscendC: 'ops.eng.ffn.a2a3_ascend_c.operator',
    OpType.FlashAttentionAscendC: 'ops.eng.flash_attention.a2a3_ascend_c.operator',
    OpType.LayerNormV4AscendC: 'ops.eng.layer_norm_v4.a2a3_ascend_c.operator',
    OpType.QuantLightningIndexer: 'ops.eng.quant_lightning_indexer.a2a3_ascend_c.operator',
    OpType.HIVM: 'ops.eng.adaptors.hivm.common.operator',
    OpType.TritonOp: 'ops.eng.adaptors.ttir.common.operator',
}
for op_type, module in expected.items():
    assert op_registry.get_handler(op_type, BackendType.ENG).__module__ == module

for backends in op_registry.get_all_mappings().values():
    handler = backends.get(BackendType.ENG)
    if handler is not None:
        package_name = handler.__module__.rsplit('.', 1)[0]
        entry = import_module(f'{package_name}.operator')
        package = import_module(package_name)
        assert getattr(entry, handler.__name__) is handler
        assert getattr(package, handler.__name__) is handler
"""
    subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, check=True)


def test_theo_buckets_match_expected_layout():
    """Allow legacy common bucket and complete registered PyTorch wrappers."""
    from importlib import import_module
    from core.common.entity import BackendType
    from core.common.op_registry import init_registry, op_registry
    from core.pipeline.tilesim_theo.pytorch_operator import PytorchTheoreticalOperator
    init_registry()
    for directory in THEO_ROOT.iterdir():
        if not directory.is_dir() or directory.name.startswith("_") or not _has_non_cache_files(directory):
            continue
        if directory.name in EXPECTED_THEO_BUCKETS:
            continue
        for filename in ("__init__.py", "operator.py", "ref_impl.py"):
            assert (directory / filename).is_file(), directory / filename
        module_name = f"ops.theo.{directory.name}.operator"
        package = import_module(f"ops.theo.{directory.name}")
        handlers = [mapping[BackendType.THEO] for mapping in op_registry.get_all_mappings().values()
                    if BackendType.THEO in mapping and mapping[BackendType.THEO].__module__ == module_name]
        assert handlers, f"Unregistered theoretical operator directory: {directory}"
        for handler in handlers:
            assert issubclass(handler, PytorchTheoreticalOperator)
            assert getattr(package, handler.__name__) is handler


def test_theoretical_registry_does_not_require_optional_torch():
    import subprocess
    import sys

    script = """
import builtins
import sys

original_import = builtins.__import__
def without_torch(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise ModuleNotFoundError('torch intentionally unavailable', name='torch')
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_torch

from core.common.entity import BackendType, OpType
from core.common.op_registry import init_registry, op_registry
init_registry()
handler = op_registry.get_handler(OpType.FlashAttentionV2, BackendType.THEO)
assert handler.__name__ == 'TheoFlashAttentionV2'
assert 'ops.theo.flash_attention_v2.ref_impl' not in sys.modules
try:
    handler.pytorch_model(None)
except ModuleNotFoundError as exc:
    assert exc.name == 'torch'
else:
    raise AssertionError('Constructing the PyTorch model must require torch')
"""
    subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, check=True)


def test_legacy_ops_directories_removed():
    """Removed source trees may leave ignored bytecode after a branch switch."""
    for name in ("engineering_model", "theoretical_model"):
        directory = REPO_ROOT / "ops" / name
        assert not directory.exists() or not _has_non_cache_files(directory), (
            f"ops/{name}/ still contains source files"
        )
