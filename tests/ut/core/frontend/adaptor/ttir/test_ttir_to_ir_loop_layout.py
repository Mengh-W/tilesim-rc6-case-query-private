# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from pathlib import Path

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, ResolvedBackend, resolve_backend
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.frontend.ir.mir.core import ForOp, MirOp, Module, TaskOp
from ops.theo.common.adaptors.ttir.ttir_adapter import _extract_arith_operations_as_tensor_data


def _repo_root() -> Path:
    cur = Path(__file__).resolve()
    for parent in cur.parents:
        if (parent / "examples/api/operator_api/ttir_examples/ttir_code").exists():
            return parent
    raise FileNotFoundError("Cannot locate repository root from test path")


def _sample_ttir(name: str) -> str:
    p = _repo_root() / "examples/api/operator_api/ttir_examples/ttir_code" / name
    return p.read_text(encoding="utf-8")


def _mk_cfg() -> ResolvedBackend:
    return resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(
            ArchName.N910B1, aic_core_num=1, aiv_core_num=1
        ),
    ))


def _module_body_range(lines: list[str]) -> tuple[int, int]:
    module_line = -1
    open_line = -1
    for i, line in enumerate(lines):
        if line.strip().startswith("module"):
            module_line = i
            if "{" in line:
                open_line = i
            break
    if module_line == -1:
        return 0, len(lines) - 1
    if open_line == -1:
        for i in range(module_line + 1, len(lines)):
            if "{" in lines[i]:
                open_line = i
                break
    if open_line == -1:
        return 0, len(lines) - 1
    depth = 0
    close_line = len(lines) - 1
    for i in range(open_line, len(lines)):
        depth += lines[i].count("{")
        depth -= lines[i].count("}")
        if depth == 0:
            close_line = i
            break
    return open_line + 1, close_line - 1


def _count_effective_ttir_ops(ttir_text: str) -> int:
    lines = ttir_text.splitlines()
    start, end = _module_body_range(lines)
    events = _extract_arith_operations_as_tensor_data(ttir_text, lines, start, end)
    return sum(1 for ev in events if 'tt.load' not in ev.raw_inst_name and 'tt.store' not in ev.raw_inst_name)


def _find_loop_end(lines: list[str], loop_start: int) -> int:
    depth = 0
    for i in range(loop_start, len(lines)):
        depth += lines[i].count("{")
        depth -= lines[i].count("}")
        if depth == 0 and i > loop_start:
            return i
    raise ValueError("Cannot find matching loop end")


def _return_mir_ops(nodes) -> list[MirOp]:
    ret = []
    for node in nodes:
        if isinstance(node, MirOp):
            ret.append(node)
        elif isinstance(node, TaskOp):
            ret.extend(_return_mir_ops(node.body))
        elif isinstance(node, ForOp):
            ret.extend(_return_mir_ops(node.body))
    return ret


def test_parallel_for_with_extra_content_keeps_pre_mid_post_and_for():
    text = _sample_ttir("compute_position_kernel.ttir")
    lines = text.splitlines()
    for_lines = [i for i, line in enumerate(lines) if "scf.for" in line]
    assert len(for_lines) >= 2, "sample should contain at least 2 top-level loops"

    first_for, second_for = for_lines[0], for_lines[1]
    mod_lines = (
        lines[:first_for]
        + ["    %outside_pre = arith.constant 0 : i32"]
        + lines[first_for:second_for]
        + ["    %outside_mid = arith.constant 1 : i32"]
        + lines[second_for:]
        + ["    %outside_post = arith.constant 2 : i32"]
    )
    ir = build_mir_from_ttir("\n".join(mod_lines), None, _mk_cfg())
    top = ir.funcs[0].body[0]
    assert isinstance(top, TaskOp)
    # IR会注入辅助op（如host null op/yield相关op），因此总量应不小于有效TTIR event数
    assert len(_return_mir_ops([top])) >= _count_effective_ttir_ops("\n".join(mod_lines))

    for_indices = [i for i, node in enumerate(top.body) if isinstance(node, ForOp)]
    assert len(for_indices) == 2
    first_idx, second_idx = for_indices
    assert first_idx > 0
    assert second_idx > first_idx + 1
    assert second_idx < len(top.body) - 1
    assert any(isinstance(node, MirOp) for node in top.body[:first_idx])
    assert any(isinstance(node, MirOp) for node in top.body[first_idx + 1:second_idx])
    assert any(isinstance(node, MirOp) for node in top.body[second_idx + 1:])


def test_nested_for_with_outside_content_keeps_outer_for_and_children():
    text = _sample_ttir("hc_split_sinkhorn_kernel.ttir")
    lines = text.splitlines()
    first_for = next(i for i, line in enumerate(lines) if "scf.for" in line)
    last_for_end = _find_loop_end(lines, first_for)

    mod_lines = (
        lines[:first_for]
        + ["    %outside_pre = arith.constant 0 : i32"]
        + lines[first_for:last_for_end + 1]
        + ["    %outside_post = arith.constant 1 : i32"]
        + lines[last_for_end + 1:]
    )
    ir = build_mir_from_ttir("\n".join(mod_lines), None, _mk_cfg())
    top = ir.funcs[0].body[0]
    assert isinstance(top, TaskOp)
    assert len(_return_mir_ops([top])) >= _count_effective_ttir_ops("\n".join(mod_lines))

    top_for_indices = [i for i, node in enumerate(top.body) if isinstance(node, ForOp)]
    assert len(top_for_indices) == 1
    root_for_idx = top_for_indices[0]
    assert root_for_idx > 0
    assert root_for_idx < len(top.body) - 1
    assert any(isinstance(node, MirOp) for node in top.body[:root_for_idx])
    assert any(isinstance(node, MirOp) for node in top.body[root_for_idx + 1:])

    root_for = top.body[root_for_idx]
    child_for_count = sum(isinstance(node, ForOp) for node in root_for.body)
    assert child_for_count >= 1


def test_ttir_adaptor_builds_ts_mir_directly():
    text = _sample_ttir("compute_position_kernel.ttir")

    module = build_mir_from_ttir(text, None, _mk_cfg())

    assert isinstance(module, Module)
    assert module.funcs[0].name == "TTIR"
    assert module.funcs[0].body
