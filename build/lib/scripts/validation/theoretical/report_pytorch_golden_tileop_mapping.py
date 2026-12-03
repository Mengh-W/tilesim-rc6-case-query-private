#!/usr/bin/env python3
"""Report level3/level4 PyTorch golden op -> TileOp costmodel mappings.

The preferred path uses ``torch.export`` and the PyTorch adaptor's real
``map_op`` registry, so the report reflects actual ATen/custom-op lowering.
When torch is unavailable, the script falls back to a conservative source scan
of the golden files; those rows are marked with ``source_scan``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import inspect
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_GOLDEN_ROOT = Path(
    os.environ.get(
        "KERNELGEN_GOLDEN_ROOT",
        "/Users/wangxingkai/PycharmProjects/ascendc-kernelgen-data/npu_benchmark",
    )
)
DEFAULT_MD = REPO_ROOT / "output" / "pytorch_golden_level3_level4_tileop_mapping.md"
DEFAULT_CSV = REPO_ROOT / "output" / "pytorch_golden_level3_level4_tileop_mapping.csv"


@dataclass
class GoldenCase:
    level: str
    index: int
    name: str
    py_path: Path
    json_path: Path


@dataclass
class MappingRow:
    level: str
    golden: str
    case: str
    source: str
    torch_target: str
    normalized_op: str
    mapping_kind: str
    support_level: str
    tileops: str
    costmodel: str
    instruction_proxy: str
    notes: str


def discover_golden_cases(root: Path, levels: set[str]) -> list[GoldenCase]:
    pattern = re.compile(r"^(?P<idx>\d+)_(?P<name>.+)\.py$")
    cases: list[GoldenCase] = []
    for level_dir in sorted(root.glob("level*")):
        if not level_dir.is_dir() or level_dir.name not in levels:
            continue
        for py_path in sorted(level_dir.glob("*.py")):
            match = pattern.match(py_path.name)
            if not match:
                continue
            idx = int(match.group("idx"))
            name = match.group("name")
            json_path = py_path.with_suffix(".json")
            if json_path.exists():
                cases.append(GoldenCase(level_dir.name, idx, name, py_path, json_path))
    return cases


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def collect_rows_with_export(cases: list[GoldenCase], strict: bool) -> list[MappingRow]:
    import torch

    from core.frontend.adaptor.pytorch.export_fx_graph import export_fx_graph_model
    from core.frontend.adaptor.pytorch.expansions.npu_adapters import register_npu_fake_impls
    from scripts.run_pytorch_theoretical_golden_st import load_golden_module, prepare_golden_case

    register_npu_fake_impls()
    rows: list[MappingRow] = []
    for case in cases:
        try:
            mod = load_golden_module(str(case.py_path), case.name)
            model, sample_inputs = prepare_golden_case(mod, 0, torch)
            node_list, _, _ = export_fx_graph_model(model, sample_inputs)
            rows.extend(rows_from_node_list(case, node_list, strict=strict))
        except Exception as exc:
            rows.append(
                MappingRow(
                    level=case.level,
                    golden=case.name,
                    case="0",
                    source="export_error",
                    torch_target="",
                    normalized_op="",
                    mapping_kind="error",
                    support_level="error",
                    tileops="",
                    costmodel="",
                    instruction_proxy="",
                    notes=f"{type(exc).__name__}: {exc}",
                )
            )
            fallback_rows = collect_rows_with_source_scan([case])
            for row in fallback_rows:
                row.source = "source_fallback"
                row.notes = (
                    (row.notes + " " if row.notes else "")
                    + f"Used because torch.export failed: {type(exc).__name__}."
                )
            rows.extend(fallback_rows)
    return rows


def rows_from_node_list(case: GoldenCase, node_list, strict: bool) -> list[MappingRow]:
    from core.frontend.adaptor.pytorch.op_mapper import METADATA_OPS, classify_op, map_op

    rows: list[MappingRow] = []
    for node in node_list:
        if node.op == "input":
            continue
        op_kind = classify_op(node.op)
        if node.op in METADATA_OPS:
            rows.append(row_for_metadata(case, "export", node.target or node.op, node.op))
            continue
        try:
            output_name = node.outputs[0] if node.outputs else f"{node.name}_out"
            dtype = node.output_dtypes[0] if node.output_dtypes else None
            shape = node.output_shapes[0] if node.output_shapes else ()
            mapping = map_op(node.op, node, dtype, shape, node.inputs, output_name, strict=strict)
            rows.append(row_for_mapping(case, "export", node.target or node.op, node.op, op_kind, mapping))
        except Exception as exc:
            rows.append(
                MappingRow(
                    level=case.level,
                    golden=case.name,
                    case="0",
                    source="export",
                    torch_target=node.target or node.op,
                    normalized_op=node.op,
                    mapping_kind="error",
                    support_level="error",
                    tileops="",
                    costmodel="",
                    instruction_proxy="",
                    notes=f"{type(exc).__name__}: {exc}",
                )
            )
    return rows


def collect_rows_with_source_scan(cases: list[GoldenCase]) -> list[MappingRow]:
    from core.frontend.adaptor.pytorch.op_mapper import classify_op, normalize_aten_name

    rows: list[MappingRow] = []
    for case in cases:
        seen: set[str] = set()
        for raw in scan_source_ops(case.py_path):
            op = normalize_source_op(raw)
            if not op or op in seen:
                continue
            seen.add(op)
            normalized = normalize_aten_name(op)
            op_kind = classify_op(normalized)
            if op_kind is None:
                rows.append(
                    MappingRow(
                        level=case.level,
                        golden=case.name,
                        case="source",
                        source="source_scan",
                        torch_target=raw,
                        normalized_op=normalized,
                        mapping_kind="unknown",
                        support_level="unknown",
                        tileops="",
                        costmodel="",
                        instruction_proxy="",
                        notes="not present in PyTorch adaptor registry; source scan may include setup/helper code",
                    )
                )
            elif op_kind.value == "metadata":
                rows.append(row_for_metadata(case, "source_scan", raw, normalized))
            elif op_kind.value == "frontend_only":
                rows.append(
                    MappingRow(
                        level=case.level,
                        golden=case.name,
                        case="source",
                        source="source_scan",
                        torch_target=raw,
                        normalized_op=normalized,
                        mapping_kind=op_kind.value,
                        support_level="frontend_only",
                        tileops="",
                        costmodel="",
                        instruction_proxy="",
                        notes="recognized by frontend but not modeled by the current theoretical backend",
                    )
                )
            else:
                rows.append(row_for_static_mapping(case, "source_scan", raw, normalized, op_kind))
    return rows


def scan_source_ops(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    aliases: dict[str, str] = {}
    ops: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                asname = alias.asname or alias.name.split(".", 1)[0]
                aliases[asname] = alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{module}.{alias.name}" if module else alias.name

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call):  # noqa: N802
            name = expr_name(node.func, aliases)
            if name:
                ops.append(name)
            self.generic_visit(node)

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != "Model":
            continue
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name in {"__init__", "forward"}:
                Visitor().visit(item)
    return ops


def expr_name(node, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = expr_name(node.value, aliases)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def normalize_source_op(raw: str) -> str | None:
    raw = raw.strip()
    if not raw:
        return None
    parts = raw.split(".")
    if raw.startswith("torch.ops.npu."):
        parts = parts[3:]
        if parts and parts[-1] in {"default", "out"}:
            parts = parts[:-1]
        return "_".join(parts)
    if raw.startswith("torch_npu."):
        if parts[-1] in {"get_npu_format"}:
            return None
        return parts[-1]
    if raw in {"torch.no_grad", "torch.autocast"}:
        return None
    if raw.startswith("torch.nn.functional."):
        return parts[-1]
    if raw.startswith("torch.nn."):
        cls = parts[-1]
        module_map = {
            "Conv1d": "conv1d",
            "Conv2d": "conv2d",
            "Conv3d": "conv3d",
            "ConvTranspose2d": "conv_transpose2d",
            "Linear": "linear",
            "LSTM": "lstm",
        }
        return module_map.get(cls)
    if raw.startswith("torch."):
        return parts[-1]
    if raw.startswith("F."):
        return parts[-1]
    if parts[-1] in {"to", "view", "reshape", "transpose", "permute", "contiguous", "squeeze", "unsqueeze"}:
        return parts[-1]
    return None


def row_for_metadata(case: GoldenCase, source: str, target: str, op: str) -> MappingRow:
    return MappingRow(
        level=case.level,
        golden=case.name,
        case="0" if source == "export" else "source",
        source=source,
        torch_target=target,
        normalized_op=op,
        mapping_kind="metadata",
        support_level="metadata",
        tileops="VIEW/metadata",
        costmodel="zero-time metadata",
        instruction_proxy="none",
        notes="shape/layout-only node in adaptor",
    )


def row_for_static_mapping(case: GoldenCase, source: str, target: str, op: str, op_kind) -> MappingRow:
    from core.frontend.adaptor.pytorch.op_mapper import DIRECT_MAP, EXPANSIONS, APPROX_DIRECT_OPS

    if op_kind.value == "direct":
        tileops = [DIRECT_MAP[op]]
        notes = APPROX_DIRECT_OPS.get(op, "")
    else:
        tileops = static_expansion_tileops(op, EXPANSIONS)
        notes = "composite expansion; source scan cannot validate runtime branch/shape specialization"
    return MappingRow(
        level=case.level,
        golden=case.name,
        case="source",
        source=source,
        torch_target=target,
        normalized_op=op,
        mapping_kind=op_kind.value,
        support_level="approx" if notes else "semantic",
        tileops=", ".join(tileop.name for tileop in tileops) if tileops else "",
        costmodel=", ".join(costmodel_name(tileop) for tileop in tileops) if tileops else "",
        instruction_proxy=", ".join(instruction_proxy(tileop) for tileop in tileops) if tileops else "",
        notes=notes,
    )


def row_for_mapping(case: GoldenCase, source: str, target: str, op: str, op_kind, mapping) -> MappingRow:
    tileops = []
    if mapping.tile_op is not None:
        tileops.append(mapping.tile_op)
    for sub_op in mapping.sub_ops or []:
        if sub_op and hasattr(sub_op[0], "name"):
            tileops.append(sub_op[0])
    tileops = dedupe_tileops(tileops)
    return MappingRow(
        level=case.level,
        golden=case.name,
        case="0",
        source=source,
        torch_target=target,
        normalized_op=op,
        mapping_kind=op_kind.value if op_kind is not None else ("composite" if mapping.is_expanded else "direct"),
        support_level=mapping.support_level,
        tileops=", ".join(tileop.name for tileop in tileops),
        costmodel=", ".join(costmodel_name(tileop) for tileop in tileops),
        instruction_proxy=", ".join(instruction_proxy(tileop) for tileop in tileops),
        notes=mapping.approx_reason or "",
    )


def dedupe_tileops(tileops):
    result = []
    seen = set()
    for tileop in tileops:
        if tileop.name not in seen:
            result.append(tileop)
            seen.add(tileop.name)
    return result


def static_expansion_tileops(op: str, expansions: dict) -> list:
    func = expansions.get(op)
    if func is None:
        return []
    try:
        text = inspect.getsource(func)
    except Exception:
        return []
    from core.common.tile_op_enum import TileOpCode

    names = re.findall(r"TileOpCode\.([A-Z0-9_]+)", text)
    if re.search(r"\b_gemm\(", text):
        names.append("GEMM")
    if re.search(r"\b_reshape\(", text):
        names.append("VIEW")
    return dedupe_tileops([TileOpCode[name] for name in names if name in TileOpCode.__members__])


def costmodel_name(tileop) -> str:
    groups = {
        "vector plain costmodel": {
            "ADD", "SUB", "SUB2", "MUL", "DIV", "MAX", "MIN", "CAST", "ADDS", "SUBS",
            "MULS", "DIVS", "MAXS", "MINS", "ABS", "EXP", "SQRT", "RELU", "REDUCE_SUM",
            "REDUCE_MAX", "REDUCE_MIN", "RSQRT", "GATHER", "RANGE", "VEC_DUP", "BROADCAST",
            "SELECT", "NOT_EQUAL", "EQUAL", "GREATER_EQUAL", "LOG", "TOPK", "TRANSPOSE",
            "CUMSUM", "ROUND", "INDEX_GATHER", "PERMUTE", "EXPAND", "PAD", "SORT_INDICES",
            "RANDOM_UNIFORM", "POW",
        },
        "cube plain costmodel": {"GEMM", "MMAD"},
        "copy plain costmodel": {"COPY"},
        "conv plain costmodel": {"CONV2D", "CONV3D", "CONV_DEPTHWISE", "CONV_TRANSPOSE2D"},
        "scatter/theoretical extra costmodel": {"SCATTER", "INDEX_PUT"},
        "metadata/zero costmodel": {"ALLOC", "VIEW", "ASSEMBLE", "BARRIER", "NULL_OP", "STORE", "LOAD"},
    }
    for name, members in groups.items():
        if tileop.name in members:
            return name
    return "registered TileOp costmodel"


def instruction_proxy(tileop) -> str:
    table = {
        "ADD": "VADD", "SUB": "VSUB", "SUB2": "VSUB", "MUL": "VMUL", "DIV": "VDIV",
        "MAX": "VMAX", "MIN": "VMIN", "ADDS": "VADDS", "SUBS": "VADDS/SUBS proxy",
        "MULS": "VMULS", "DIVS": "VMULS/DIVS proxy", "MAXS": "VMAXS", "MINS": "VMINS",
        "ABS": "VABS", "EXP": "VEXP", "SQRT": "VSQRT", "RELU": "VRELU/select proxy",
        "RSQRT": "VSQRT + reciprocal proxy", "BROADCAST": "VBRCB", "SELECT": "VSEL",
        "NOT_EQUAL": "VCMPV_NE", "EQUAL": "VCMPV_EQ", "GREATER_EQUAL": "VCMPV_GE",
        "LOG": "VLOG proxy", "TRANSPOSE": "VTRANS/VNCHWCONV proxy",
        "PERMUTE": "VTRANS/data movement proxy", "EXPAND": "VBRCB", "PAD": "VEC movement proxy",
        "GATHER": "VSEL/gather proxy", "INDEX_GATHER": "VSEL/gather proxy",
        "INDEX_PUT": "scatter/writeback proxy", "SCATTER": "AIV_MTE3 scatter proxy",
        "RANGE": "vector index generation proxy", "RANDOM_UNIFORM": "vector RNG/fill proxy",
        "VEC_DUP": "VDUP", "TOPK": "VCMPV_GE + VSEL sort/select proxy",
        "SORT_INDICES": "VCMPV_GE + VSEL sort proxy", "CUMSUM": "prefix VADD scan proxy",
        "ROUND": "VCONV/round proxy", "CAST": "VCONV family", "POW": "VEXP/log-mul proxy",
        "REDUCE_SUM": "VADD + VCGADD", "REDUCE_MAX": "VMAX + VCGMAX", "REDUCE_MIN": "VMIN + VCGMIN",
        "GEMM": "CUBE/MMAD proxy + GM/L1 bandwidth", "MMAD": "CUBE/MMAD",
        "CONV2D": "im2col/GEMM cube proxy", "CONV3D": "3D conv GEMM cube proxy",
        "CONV_DEPTHWISE": "VMUL + VADD depthwise proxy", "CONV_TRANSPOSE2D": "transpose-conv GEMM cube proxy",
        "COPY": "src/dst mem_loc dispatch: MTE2/MTE3/MTE1/FIXPIPE/VCOPY",
        "ALLOC": "none", "VIEW": "none", "ASSEMBLE": "none", "BARRIER": "sync only",
        "NULL_OP": "none", "STORE": "none", "LOAD": "none",
    }
    return table.get(tileop.name, "registered instruction proxy")


def aggregate_rows(rows: list[MappingRow]) -> list[MappingRow]:
    by_key: dict[tuple, MappingRow] = {}
    for row in rows:
        key = (
            row.level,
            row.golden,
            row.source,
            row.torch_target,
            row.normalized_op,
            row.mapping_kind,
            row.support_level,
            row.tileops,
            row.costmodel,
            row.instruction_proxy,
            row.notes,
        )
        if key not in by_key:
            by_key[key] = row
    return sorted(by_key.values(), key=lambda r: (r.level, natural_key(r.golden), r.normalized_op, r.torch_target))


def natural_key(text: str):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def write_csv(rows: list[MappingRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MappingRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def write_markdown(rows: list[MappingRow], path: Path, golden_root: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# PyTorch Golden Level3/Level4 TileOp Mapping",
        "",
        "This file is generated by `PYTHONPATH=. python scripts/validation/theoretical/report_pytorch_golden_tileop_mapping.py`.",
        "",
        f"- Golden root: `{golden_root}`",
        f"- Collection mode: `{mode}`",
        "- Scope: `level3`, `level4` golden workloads.",
        "",
        "## Columns",
        "",
        "| Column | Meaning |",
        "|---|---|",
        "| `torch_target` | ATen/custom target from `torch.export`, or source-level call when torch is unavailable. |",
        "| `normalized_op` | Canonical key used by the PyTorch adaptor registry. |",
        "| `mapping_kind` | `direct`, `composite`, `metadata`, `frontend_only`, `unknown`, or `error`. |",
        "| `tileops` | TileOpCode sequence used by the backend. Composite rows are deduplicated for readability. |",
        "| `instruction_proxy` | Backend instruction family/proxy used by the TileOp costmodel. |",
        "",
        "## Mapping Table",
        "",
        "| Level | Golden | Source | Torch ATen/custom op | Normalized op | Mapping | Support | TileOp costmodel | Instruction/proxy | Notes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                md_escape(value)
                for value in [
                    row.level,
                    row.golden,
                    row.source,
                    row.torch_target,
                    row.normalized_op,
                    row.mapping_kind,
                    row.support_level,
                    row.costmodel,
                    row.instruction_proxy,
                    row.notes,
                ]
            )
            + " |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def md_escape(value) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br/>")
    return text or "-"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-root", type=Path, default=DEFAULT_GOLDEN_ROOT)
    parser.add_argument("--levels", default="level3,level4")
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--mode",
        choices=["auto", "export", "source"],
        default="auto",
        help="auto uses torch.export when torch is importable, otherwise source scan.",
    )
    args = parser.parse_args(argv)

    levels = {part.strip() for part in args.levels.split(",") if part.strip()}
    cases = discover_golden_cases(args.golden_root, levels)
    if not cases:
        raise SystemExit(f"no golden cases found under {args.golden_root} for levels {sorted(levels)}")

    actual_mode = args.mode
    if actual_mode == "auto":
        actual_mode = "export" if torch_available() else "source"
    if actual_mode == "export":
        if not torch_available():
            raise SystemExit("torch is not importable; use --mode source or run on a torch environment")
        rows = collect_rows_with_export(cases, strict=True)
    else:
        rows = collect_rows_with_source_scan(cases)

    rows = aggregate_rows(rows)
    write_csv(rows, args.csv)
    write_markdown(rows, args.md, args.golden_root, actual_mode)
    print(f"[mapping] cases={len(cases)} rows={len(rows)} mode={actual_mode}")
    print(f"[mapping] markdown={args.md}")
    print(f"[mapping] csv={args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
