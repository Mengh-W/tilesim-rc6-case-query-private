# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
HIVM MLIR解析工具类

提供解析MLIR文本格式的工具函数，包括:
- MemRef类型解析
- scf.for循环解析
- HIVM指令解析
- 函数定义解析
"""
import re
from dataclasses import dataclass, field
from typing import Optional

from core.common.entity import DType, MemLoc
from core.frontend.adaptor.hivm.hivm_mem_mapping import hivm_mem_to_memloc


@dataclass
class MemRefInfo:
    """MemRef类型信息"""
    shape: list[int | str]  # 维度大小，动态维度用 '?' 或字符串表示
    dtype: DType
    mem_loc: MemLoc
    strides: Optional[list[int]] = None
    offset: Optional[int | str] = None


@dataclass
class ForLoopInfo:
    """scf.for循环信息"""
    iter_var: str  # 迭代变量名
    lower_bound: str  # 下界表达式
    upper_bound: str  # 上界表达式
    step: str  # 步长表达式
    iter_args: list[str]  # 迭代参数
    iter_arg_inits: list[str]  # 迭代参数的初值
    result_vars: list[str]  # 循环返回值（多返回值展开为 %name#N）
    body_lines: list[str]  # 循环体行
    end_line_idx: int  # 循环结束的行索引


@dataclass
class FuncInfo:
    """函数定义信息"""
    name: str  # 函数名
    args: list[tuple[str, str, dict]]  # (参数名, 类型, 属性)
    attrs: dict  # 函数属性
    core_type: str  # AIC 或 AIV
    body_lines: list[str]  # 函数体行
    end_line_idx: int = 0  # 函数定义最后一行；声明等于起始行


@dataclass
class FunctionCallInfo:
    """普通 MLIR ``call``/``func.call`` 的结构化信息。"""
    callee: str
    args: list[tuple[str, Optional[str]]]
    results: list[str]
    result_types: list[str]
    attrs: dict[str, str | bool]


@dataclass
class VectorFunctionCallInfo:
    """Outlined HiVM vector-function call information."""
    callee: str
    args: list[tuple[str, Optional[str]]]
    attrs: dict[str, str | bool]


@dataclass
class VectorFunctionInstructionInfo:
    """One register-based instruction from an outlined A5 vector function."""
    inst: str
    raw_name: str
    operands: list[str]
    results: list[str]
    operand_types: list[str]
    result_types: list[str]
    dtype: Optional[str] = None
    memory_operands: dict = field(default_factory=dict)
    operand_constants: list = field(default_factory=list)
    repeat: int = 1
    # Structured VF loops must retain their lexical nesting.  A flat repeat
    # loses ordering for ``outer-op; inner-loop; outer-op`` and made every
    # A5 ``scf.for`` look like one execution.  Each entry is ``(loop id,
    # trip count)``; the id distinguishes adjacent loops with the same count.
    loop_path: tuple[tuple[int, int], ...] = ()


_VF_INTRINSIC_PREFIXES = (
    ('por.', 'POR'),
    ('pand.', 'PAND'),
    ('movvp', 'MOVVP'),
    ('pstu.', 'PSTU'),
    ('vci', 'VCI'),
    ('vor.', 'VOR'),
    ('vintlv', 'VINTLV'),
    ('vdintlv', 'VDINTLV'),
    ('vcvtff.bf162f32', 'VCVT_BF16_TO_F32'),
    ('vcvtii.s322u8', 'VCVT_S32_TO_U8'),
    ('pge.', 'VMASK'),
    ('plt.', 'VMASK'),
    ('vldsx2', 'VLDSX2'),
    ('vldas', 'VLDAS'),
    ('vldus', 'VLDUS'),
    ('vld', 'VLDS'),
    ('vstus', 'VSTUS'),
    ('vstas', 'VSTAS'),
    ('vsstb', 'VSSTB'),
    ('vst', 'VSTS'),
    ('vbr', 'VBR'),
    ('vdups', 'VDUP'),
    ('vadds', 'VADDS'),
    ('vadd', 'VADD'),
    ('vsubs', 'VSUB'),
    ('vsub', 'VSUB'),
    ('vmuls', 'VMULS'),
    ('vmul', 'VMUL'),
    ('vdivs', 'VDIVS'),
    ('vdiv', 'VDIV'),
    ('vexpdif', 'VEXPDIF'),
    ('vexp', 'VEXP'),
    ('vln', 'VLN'),
    ('vabs', 'VABS'),
    ('vrsqrt', 'VRSQRT'),
    ('vsqrt', 'VSQRT'),
    ('vmaxs', 'VMAXS'),
    ('vmax', 'VMAX'),
    ('vmins', 'VMINS'),
    ('vmin', 'VMIN'),
    ('vsel', 'VSEL'),
    ('vand', 'VAND'),
    ('vcgadd', 'VCGADD'),
    ('vcgmax', 'VCGMAX'),
    ('vcgmin', 'VCGMIN'),
    ('vcadd', 'VCADD'),
    ('vcmax', 'VCMAX'),
    ('vcmin', 'VCMIN'),
    ('vcmp.eq', 'VCMP_EQ'),
    ('vcmp.ne', 'VCMP_NE'),
    ('vcmp.ge', 'VCMP_GE'),
    ('vcmp.gt', 'VCMP_GT'),
    ('vcmp.le', 'VCMP_LE'),
    ('vcmp.lt', 'VCMP_LT'),
    ('vcvtff.f322bf16', 'VCVT_F32_TO_BF16'),
    ('vcvtif.s322f32', 'VCVT_S32_TO_F32'),
    ('vcvtff.f322f16', 'VCVT_F32_TO_F16'),
    ('vcvtff.f162f32', 'VCVT_F16_TO_F32'),
    ('vcvtsf.f322s32', 'VCVT_F32_TO_S32'),
    ('vcvtfs.s322f32', 'VCVT_S32_TO_F32'),
)

# MLIR multi-result values are referenced as ``%value#0``/``%value#1``.
# Treat the projection suffix as part of the SSA identity; dropping it merges
# independent vector results and can also confuse them with a predicate that
# happens to reuse the numeric base name in another region.
_VF_SSA_TOKEN = r'%[\w.-]+(?:#[0-9]+)?'


def _scope_vector_function_lines(body_lines: list[str], *, scope_ifs: bool = False, bindings: dict | None = None) -> list[str]:
    """Give nested-region SSA definitions distinct names before flattening VF IR."""
    output = list(body_lines)
    def rename(line, names):
        def token(match):
            base, sep, projection = match.group().partition('#')
            return names.get(base, base) + (sep + projection if sep else '')
        return re.sub(_VF_SSA_TOKEN, token, line)
    def visit(start, end, inherited, scope):
        names = dict(inherited)
        index = start
        while index < end:
            line = body_lines[index]
            definition = re.match(r'\s*(%[\w.-]+(?::\d+)?(?:\s*,\s*%[\w.-]+(?::\d+)?)*)\s*=', line)
            if definition:
                for raw in re.findall(r'%[\w.-]+', definition.group(1)):
                    names[raw] = raw + (f'__region{scope}' if scope else '')
                    if bindings is not None:
                        # Apply explicit source SSA bindings to every lexical definition.
                        # Never copy computed registry values into another region.
                        for key, value in list(bindings.items()):
                            if key == raw or key.startswith(raw + '#'):
                                bindings.setdefault(names[raw] + key[len(raw):], value)
            if scope_ifs and re.search(r'\bscf\.if\b', line) and line.rstrip().endswith('{'):
                depth = 1
                otherwise = None
                stop = None
                for cursor in range(index + 1, end):
                    candidate = body_lines[cursor]
                    if depth == 1 and re.match(r'\s*}\s*else\s*{', candidate):
                        otherwise = cursor
                    depth += candidate.count('{') - candidate.count('}')
                    if depth == 0:
                        stop = cursor
                        break
                if stop is None:
                    raise ValueError('Unterminated scf.if while scoping HiVM SSA')
                output[index] = rename(line, names)
                visit(index + 1, otherwise if otherwise is not None else stop, names, index + 1)
                if otherwise is not None:
                    output[otherwise] = rename(body_lines[otherwise], names)
                    visit(otherwise + 1, stop, names, otherwise + 1)
                output[stop] = rename(body_lines[stop], names)
                index = stop + 1
                continue
            loop = parse_for_loop(body_lines, index)
            if loop:
                child_names = dict(names)
                for raw in [loop.iter_var, *loop.iter_args]:
                    child_names[raw] = f'{raw}__region{index + 1}'
                # Bounds/initial values are evaluated in the enclosing scope.
                header = rename(line, names)
                for raw in [loop.iter_var, *loop.iter_args]:
                    old = names.get(raw, raw)
                    header = re.sub(re.escape(old) + r'(?=\s*=)', child_names[raw], header)
                output[index] = header
                visit(index + 1, loop.end_line_idx, child_names, index + 1)
                output[loop.end_line_idx] = rename(body_lines[loop.end_line_idx], names)
                index = loop.end_line_idx + 1
            else:
                output[index] = rename(line, names)
                index += 1
    visit(0, len(body_lines), {}, 0)
    # Preserve original source coordinates across SSA renaming.
    return [type(raw)(line, raw.source_line) if hasattr(raw, 'source_line') else line
            for raw, line in zip(body_lines, output)]


def _vector_function_loop_repeats(body_lines: list[str]) -> dict[str, int]:
    """Recover canonical register-loop trip counts keyed by body block label."""
    constants = {}
    for line in body_lines:
        match = re.search(
            r'(%[\w-]+)\s*=\s*(?:llvm\.mlir\.constant|arith\.constant)\s*\(?\s*(-?\d+)',
            line,
        )
        if match:
            constants[match.group(1)] = int(match.group(2))

    repeats = {}
    for index, line in enumerate(body_lines):
        header_match = re.match(r'\s*(\^bb[\w.-]+)\((%[\w-]+):', line)
        if not header_match:
            continue
        header, induction = header_match.groups()
        window = body_lines[index:index + 6]
        compare = next((re.search(
            rf'(?:arith\.cmpi\s+slt,|llvm\.icmp\s+"slt")\s*{re.escape(induction)},\s*(%[\w-]+)',
            candidate,
        ) for candidate in window if 'cmp' in candidate), None)
        branch = next((re.search(
            r'(?:cf|llvm)\.cond_br\s+%[\w-]+,\s*(\^bb[\w.-]+),', candidate
        ) for candidate in window if 'cond_br' in candidate), None)
        if not compare or not branch:
            continue
        bound = constants.get(compare.group(1))
        body_label = branch.group(1)
        initial = None
        for candidate in reversed(body_lines[:index]):
            initial_match = re.search(
                rf'(?:cf|llvm)\.br\s+{re.escape(header)}\((%[\w-]+)(?:\s*,|\s*:)', candidate
            )
            if initial_match:
                initial = constants.get(initial_match.group(1))
                break
        step = None
        in_body = False
        for candidate in body_lines:
            label_match = re.match(r'\s*(\^bb[\w.-]+)', candidate)
            if label_match:
                in_body = label_match.group(1) == body_label
            if not in_body:
                continue
            step_match = re.search(
                rf'(?:arith\.addi|llvm\.add)\s+{re.escape(induction)},\s*(%[\w-]+)', candidate
            )
            if step_match:
                step = constants.get(step_match.group(1))
                break
        if bound is not None and initial is not None and step and step > 0:
            repeats[body_label] = max(0, (bound - initial + step - 1) // step)
    return repeats


def _vector_function_structured_loop_paths(
    body_lines: list[str],
) -> tuple[dict[int, tuple[tuple[int, int], ...]], list[str]]:
    """Return the lexical ``scf.for`` path for every VF body line.

    HiVM's A5 VF outlining commonly keeps register intrinsics inside
    structured loops rather than lowering them to CFG blocks.  The previous
    CFG-only recovery silently executed such bodies once.  Keep the complete
    loop path so lowering can construct nested :class:`VfLoopOp` nodes.
    """
    constants: dict[str, int] = {}
    for line in body_lines:
        match = re.search(
            r'(%[\w.-]+)\s*=\s*(?:llvm\.mlir\.constant|arith\.constant)\s*\(?\s*(-?\d+)',
            line,
        )
        if match:
            constants[match.group(1)] = int(match.group(2))

    paths: dict[int, tuple[tuple[int, int], ...]] = {}
    unresolved: list[str] = []

    def resolve(token: str) -> Optional[int]:
        if token in constants:
            return constants[token]
        try:
            return int(token)
        except ValueError:
            return None

    def visit(start: int, end: int, path: tuple[tuple[int, int], ...]) -> None:
        index = start
        while index < end:
            loop = parse_for_loop(body_lines, index)
            if loop is None:
                paths[index] = path
                index += 1
                continue
            lower = resolve(loop.lower_bound)
            upper = resolve(loop.upper_bound)
            step = resolve(loop.step)
            if lower is None or upper is None or step is None or step == 0:
                unresolved.append(body_lines[index].strip())
                trip_count = 1
            elif step > 0:
                trip_count = max(0, (upper - lower + step - 1) // step)
            else:
                stride = -step
                trip_count = max(0, (lower - upper + stride - 1) // stride)
            loop_path = path + ((index, trip_count),)
            # The parsed body occupies the original lines immediately after
            # the header and before ``end_line_idx``.
            visit(index + 1, loop.end_line_idx, loop_path)
            index = loop.end_line_idx + 1

    visit(0, len(body_lines), ())
    return paths, unresolved


def _vector_function_value_aliases(body_lines: list[str]) -> dict[str, str]:
    """Recover zero-cost casts and loop-carried SSA aliases used around VF intrinsics."""
    aliases = {}
    for line in body_lines:
        cast = re.search(
            r'(%[\w.-]+)\s*=\s*(?:builtin\.unrealized_conversion_cast|llvm\.bitcast)\s+(%[\w.-]+)', line
        )
        if cast:
            aliases[cast.group(1)] = cast.group(2)

    # VSTUS returns an alignment state and post-update address in a struct.
    # Neither is a vector register data result.  Tie extracts/loop-carried
    # state to the same logical state consumed by VSTAS.
    structs = {}
    for line in body_lines:
        store = re.search(r'(%[\w.-]+)\s*=\s*"hivm_regbaseintrins\.intr\.hivm\.(?:vstus|pstu)[^"\n]*"\(([^)]*)\)', line)
        if store:
            operands = re.findall(_VF_SSA_TOKEN, store.group(2))
            if len(operands) >= 3:
                state_index = 2 if ".pstu" in line else 3
                structs[store.group(1)] = (operands[state_index], operands[1])
        extract = re.search(r'(%[\w.-]+)\s*=\s*llvm\.extractvalue\s+(%[\w.-]+)\[(\d+)\]', line)
        if extract and extract.group(2) in structs:
            aliases[extract.group(1)] = structs[extract.group(2)][int(extract.group(3))]
    vector_structs = set()
    for line in body_lines:
        definition = re.search(r'(%[\w.-]+)\s*=\s*"hivm_regbaseintrins\.intr\.hivm\.(?:v(?:d)?intlv|vldus|vldsx2|plt)[^"]*', line)
        if definition:
            vector_structs.add(definition.group(1))
        extract = re.search(r'(%[\w.-]+)\s*=\s*llvm\.extractvalue\s+(%[\w.-]+)\[(\d+)\]', line)
        if extract and extract.group(2) in vector_structs:
            aliases[extract.group(1)] = f'{extract.group(2)}#{extract.group(3)}'
    for index in range(len(body_lines)):
        loop = parse_for_loop(body_lines, index)
        if loop is None or not loop.iter_args:
            continue
        # Only the yield belonging to this loop, not a nested reduction.
        depth = 0
        yielded = []
        for line in loop.body_lines:
            if depth == 0 and line.strip().startswith('scf.yield'):
                yielded = re.findall(_VF_SSA_TOKEN, line.split(':', 1)[0])
            depth += line.count('{') - line.count('}')
        for arg, initial, result, final in zip(loop.iter_args, loop.iter_arg_inits, loop.result_vars, yielded):
            initial = _resolve_vector_function_alias(initial, aliases)
            aliases[arg] = initial
            final = _resolve_vector_function_alias(final, aliases)
            if final != initial:
                aliases[final] = initial
            aliases[result] = initial

    # A register accumulator commonly travels through a block argument. Use
    # the backedge value as its identity so vfsimulator sees the recurrence.
    for index, line in enumerate(body_lines):
        header = re.match(r'\s*(\^bb[\w.-]+)\((.*?)\):', line)
        if not header:
            continue
        formals = re.findall(_VF_SSA_TOKEN, header.group(2))
        initial_args = None
        for candidate in reversed(body_lines[:index]):
            branch = re.search(
                rf'(?:cf|llvm)\.br\s+{re.escape(header.group(1))}\((.*?)\s*:', candidate
            )
            if branch:
                initial_args = re.findall(_VF_SSA_TOKEN, branch.group(1))
                break
        backedge_args = None
        for candidate in body_lines[index + 1:]:
            branch = re.search(
                rf'(?:cf|llvm)\.br\s+{re.escape(header.group(1))}\((.*?)\s*:', candidate
            )
            if branch:
                backedge_args = re.findall(_VF_SSA_TOKEN, branch.group(1))
        if (initial_args and backedge_args
                and len(initial_args) == len(formals) == len(backedge_args)):
            for formal, initial, backedge in zip(formals[1:], initial_args[1:], backedge_args[1:]):
                initial = _resolve_vector_function_alias(initial, aliases)
                backedge = _resolve_vector_function_alias(backedge, aliases)
                aliases[formal] = initial
                aliases[backedge] = initial
    return aliases


def _resolve_vector_function_alias(name: str, aliases: dict[str, str]) -> str:
    seen = []
    while name in aliases and name not in seen:
        seen.append(name)
        name = aliases[name]
    return name


def _vector_function_signature_types(line: str) -> tuple[list[str], list[str]]:
    """Return the explicit MLIR input/result types of a quoted intrinsic."""
    signature = re.search(
        r'\)\s*(?:\{[^{}]*\}\s*)?:\s*\((.*?)\)\s*->\s*(.+?)(?:\s+loc\(|$)',
        line.strip(),
    )
    if not signature:
        return [], []
    operand_types = _split_top_level_csv(signature.group(1))
    result_text = signature.group(2).strip()
    if result_text == '()':
        return operand_types, []
    if result_text.startswith('(') and result_text.endswith(')'):
        result_text = result_text[1:-1]
    return operand_types, _split_top_level_csv(result_text)


def _vector_function_element_dtype(type_text: str) -> Optional[str]:
    """Extract the scalar element spelling from an MLIR scalar/vector type."""
    matches = re.findall(r'bf16|f\d+|i\d+', type_text)
    return matches[-1] if matches else None


def parse_vector_function_instructions(body_lines: list[str], *, formals=(), affine_maps=None, scalar_bindings=None) -> list[VectorFunctionInstructionInfo]:
    """Parse the register-based intrinsic stream in an outlined A5 VF body.

    Non-intrinsic LLVM bookkeeping is intentionally ignored: it computes
    addresses and loop control, while the quoted register intrinsics are the
    executable vector instruction stream consumed by TileSim's VF model.
    Unknown intrinsics are retained as ``VPLACEHOLDER`` instead of disappearing.
    """
    from .vf_control import normalize_control
    body_lines = normalize_control(_scope_vector_function_lines(body_lines, scope_ifs=True), scalar_bindings)
    from .vf_address import vector_pointer_descriptors
    memory = vector_pointer_descriptors(body_lines, formals, affine_maps)
    constants = {}
    for line in body_lines:
        match = re.search(r'(%[\w.-]+)\s*=\s*(?:llvm\.mlir\.constant\(\s*|arith\.constant\s+)(-?\d+)\s*:', line)
        if match:
            constants[match[1]] = int(match[2])
    instructions = []
    pattern = re.compile(
        rf'(?:(?P<results>{_VF_SSA_TOKEN}(?:\s*,\s*{_VF_SSA_TOKEN})*)\s*=\s*)?'
        r'"hivm_regbaseintrins\.intr\.hivm\.(?P<name>[^"]+)"\((?P<operands>[^)]*)\)'
    )
    loop_repeats = _vector_function_loop_repeats(body_lines)
    structured_loop_paths, unresolved = _vector_function_structured_loop_paths(body_lines)
    if unresolved:
        raise ValueError(f'Unresolved HiVM VF loops: {unresolved}')
    aliases = _vector_function_value_aliases(body_lines)
    # Bitcasts reinterpret the same physical register. Keep the producer's
    # type for dependency identity; the intrinsic still determines its form.
    bitcast_types = {}
    for line in body_lines:
        cast = re.search(r'(%[\w.-]+)\s*=\s*llvm\.bitcast\s+(%[\w.-]+)\s*:\s*(vector<[^>]+>)\s+to\s+vector<[^>]+>', line)
        if cast:
            source = _resolve_vector_function_alias(cast.group(2), aliases)
            bitcast_types.setdefault(source, cast.group(3))
    current_repeat = 1
    alignment_states = set()
    for line_index, line in enumerate(body_lines):
        label_match = re.match(r'\s*(\^bb[\w.-]+)', line)
        if label_match:
            current_repeat = loop_repeats.get(label_match.group(1), 1)
        match = pattern.search(line.strip())
        if not match:
            continue
        raw_name = match.group('name')
        if raw_name == 'init.vector.align.data':
            continue  # Alignment state initialization has no datapath instruction.
        inst = next((mapped for prefix, mapped in _VF_INTRINSIC_PREFIXES
                     if raw_name.startswith(prefix)), 'VPLACEHOLDER')
        operand_types, result_types = _vector_function_signature_types(line)
        result_names = [
            _resolve_vector_function_alias(name, aliases)
            for name in re.findall(_VF_SSA_TOKEN, match.group('results') or '')
        ]
        raw_operands = re.findall(_VF_SSA_TOKEN, match.group('operands'))
        # Register recurrences may share a logical identity. LLVM pointers must
        # retain the actual GEP, not the undef seed of a post-update loop result.
        operand_names = [
            name if index < len(operand_types) and ('!llvm.ptr' in operand_types[index] or 'memref<' in operand_types[index])
            else _resolve_vector_function_alias(name, aliases)
            for index, name in enumerate(raw_operands)
        ]
        if inst in {'VSTUS', 'PSTU'} and len(operand_names) >= 3:
            alignment_states.add(operand_names[2 if inst == 'PSTU' else 3])
        elif inst == 'VSTAS' and operand_names[0] not in alignment_states:
            # An unsupported predicate-store producer (e.g. PSTU) cannot be
            # replaced by a numeric store or a source-less flush.
            inst = 'VPLACEHOLDER'
        operand_types, result_types = _vector_function_signature_types(line)
        if inst in {'VINTLV', 'VDINTLV', 'VLDUS', 'VLDSX2', 'VMASK'} and result_names and result_types:
            struct = re.fullmatch(r'!llvm.struct<\((.*)\)>', result_types[0])
            if struct:
                result_types = ["!llvm." + typ if typ.startswith("ptr<") else typ
                                for typ in _split_top_level_csv(struct.group(1))]
                result_names = [f'{result_names[0]}#{i}' for i in range(len(result_types))]
        dtype = next((
            _vector_function_element_dtype(type_text)
            for type_text in result_types
            if _vector_function_element_dtype(type_text) is not None
        ), None)
        if inst == 'VSTUS':
            dtype = _vector_function_element_dtype(operand_types[0])
        if dtype is None:
            dtype = next((
                _vector_function_element_dtype(type_text)
                for type_text in operand_types
                if "vector<" in type_text and _vector_function_element_dtype(type_text) is not None
            ), None)
        operand_types = [bitcast_types.get(name, typ)
                         for name, typ in zip(operand_names, operand_types)]
        instructions.append(VectorFunctionInstructionInfo(
            inst=inst,
            raw_name=raw_name,
            operands=operand_names,
            results=result_names,
            operand_types=operand_types,
            result_types=result_types,
            dtype=dtype,
            memory_operands={name: memory[name] for name in operand_names if name in memory},
            operand_constants=[constants.get(name) for name in raw_operands],
            repeat=current_repeat,
            loop_path=structured_loop_paths.get(line_index, ()),
        ))
    return instructions


def _split_top_level_csv(text: str) -> list[str]:
    """Split a comma separated MLIR fragment without splitting nested types."""
    parts = []
    start = 0
    depth = 0
    for idx, char in enumerate(text):
        if char in '<([{':
            depth += 1
        elif char in '>)]}':
            depth = max(0, depth - 1)
        elif char == ',' and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_vector_function_call(line: str) -> Optional[VectorFunctionCallInfo]:
    """Parse a ``func.call`` marked with the ``hivm.vector_function`` attr.

    A5 HiVM dumps after VF outlining contain calls but may omit the outlined
    function bodies. Preserve the callee, operands and metadata so the adaptor
    can lower the call to an explicit, auditable ``ts.vf`` node.
    """
    if 'call' not in line or 'hivm.vector_function' not in line:
        return None
    match = re.search(
        r'(?:func\.)?call\s+@([\w.$-]+)\s*\((.*?)\)\s*\{([^}]*)\}\s*:\s*\((.*)\)\s*->',
        line.strip(),
    )
    if not match:
        return None
    arg_names = re.findall(r'%[\w.-]+(?:#[0-9]+)?', match.group(2))
    arg_types = _split_top_level_csv(match.group(4))
    attrs_text = match.group(3)
    attrs: dict[str, str | bool] = {'hivm.vector_function': True}
    if 'no_inline' in attrs_text:
        attrs['no_inline'] = True
    return VectorFunctionCallInfo(
        callee=match.group(1),
        args=[(name, arg_types[idx] if idx < len(arg_types) else None)
              for idx, name in enumerate(arg_names)],
        attrs=attrs,
    )


def _expand_ssa_results(result_text: str) -> list[str]:
    """Expand ``%r:3`` to MLIR's projected identities ``%r#0..2``."""
    result_text = result_text.strip()
    if not result_text:
        return []
    results: list[str] = []
    for item in _split_top_level_csv(result_text):
        match = re.fullmatch(r'(%[\w.-]+)(?::(\d+))?', item.strip())
        if not match:
            continue
        base, count = match.groups()
        if count is None:
            results.append(base)
        else:
            results.extend(f'{base}#{index}' for index in range(int(count)))
    return results


def parse_function_call(line: str) -> Optional[FunctionCallInfo]:
    """Parse a non-VF ``call`` while retaining operand/result types.

    HiVM AIC dumps use both ``call`` and ``func.call``.  Some callees have an
    in-module body, while meta-op helpers are declarations only and therefore
    require an adaptor-side semantic summary.
    """
    if 'call' not in line or 'hivm.vector_function' in line:
        return None
    match = re.match(
        r'(?:(?P<results>%[\w.-]+(?::\d+)?(?:\s*,\s*%[\w.-]+(?::\d+)?)*)\s*=\s*)?'
        r'(?:func\.)?call\s+@(?P<callee>[\w.$-]+)\s*\((?P<args>.*?)\)'
        r'(?:\s*\{(?P<attrs>[^}]*)\})?\s*:\s*\((?P<arg_types>.*)\)'
        r'\s*->\s*(?P<result_types>.+)$',
        line.strip(),
    )
    if not match:
        return None
    arg_names = re.findall(r'%[\w.-]+(?:#[0-9]+)?', match.group('args'))
    arg_types = _split_top_level_csv(match.group('arg_types'))
    result_types_text = match.group('result_types').strip()
    if result_types_text == '()':
        result_types: list[str] = []
    elif result_types_text.startswith('(') and result_types_text.endswith(')'):
        result_types = _split_top_level_csv(result_types_text[1:-1])
    else:
        result_types = [result_types_text]
    attrs_text = match.group('attrs') or ''
    return FunctionCallInfo(
        callee=match.group('callee'),
        args=[
            (name, arg_types[index] if index < len(arg_types) else None)
            for index, name in enumerate(arg_names)
        ],
        results=_expand_ssa_results(match.group('results') or ''),
        result_types=result_types,
        attrs={item.strip(): True for item in attrs_text.split(',') if item.strip()},
    )


def parse_dtype(dtype_str: str) -> DType:
    """
    解析数据类型字符串

    Args:
        dtype_str: MLIR数据类型字符串，如 'f16', 'f32', 'i32'

    Returns:
        对应的DType枚举值
    """
    dtype_mapping = {
        'f16': DType.FP16,
        'fp16': DType.FP16,
        'bf16': DType.BF16,
        'f32': DType.FP32,
        'fp32': DType.FP32,
        'hf32': DType.HF32,
        'f8': DType.FP8,
        'fp8': DType.FP8,
        'i1': DType.BOOL,
        'i8': DType.INT8,
        'i16': DType.INT16,
        'i32': DType.INT32,
        'i64': DType.INT64,
        'ui8': DType.UINT8,
        'ui64': DType.UINT64,
        'bool': DType.BOOL,
    }
    dtype_lower = dtype_str.lower()
    if dtype_lower in dtype_mapping:
        return dtype_mapping[dtype_lower]
    # 默认返回FP32
    return DType.FP32


def _parse_strides_and_offset(memref_str):
    # 解析stride和offset
    strides = None
    offset = None
    strided_match = re.search(r'strided<\[(.+?)\](?:,\s*offset:\s*(\S+))?>', memref_str)
    if strided_match:
        strides_str = strided_match.group(1)
        # 解析strides，处理 '?' 的情况
        strides = []
        for s in strides_str.split(','):
            s = s.strip()
            if s == '?':
                strides.append('?')
            else:
                try:
                    strides.append(int(s))
                except ValueError:
                    strides.append(s)  # 动态stride用字符串表示
        if strided_match.group(2):
            offset_str = strided_match.group(2)
            try:
                offset = int(offset_str)
            except ValueError:
                offset = offset_str  # 动态offset
    return strides, offset


def _parse_memref_shape(parts):
    shape = []
    for part in parts[:-1]:
        part = part.strip()
        if part == '?' or part == '':
            shape.append('?')
        else:
            try:
                shape.append(int(part))
            except ValueError:
                shape.append(part)  # 动态维度用字符串表示
    return shape


def parse_memref(memref_str: str) -> MemRefInfo:
    """
    解析memref类型字符串

    支持格式:
    - memref<64x128xf16, #hivm.address_space<gm>>
    - memref<?xi8, #hivm.address_space<gm>>
    - memref<64x128xf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>

    Args:
        memref_str: memref类型字符串

    Returns:
        MemRefInfo对象
    """
    # 提取形状和数据类型部分
    # 需要正确处理嵌套的 <>
    # 找到 memref< 的起始位置
    start = memref_str.find('memref<')
    if start == -1:
        raise ValueError(f"Invalid memref format: {memref_str}")

    # 从 memref< 后面开始，找到匹配的 >
    start += 7  # 跳过 'memref<'
    depth = 1
    i = start
    while i < len(memref_str) and depth > 0:
        if memref_str[i] == '<':
            depth += 1
        elif memref_str[i] == '>':
            depth -= 1
        i += 1

    # 提取 memref<...> 内部的内容
    # 如果 depth == 0，说明找到了匹配的 >，i-1 是 > 的位置
    # 如果 depth > 0，说明没有匹配的 >，取到字符串末尾
    if depth == 0:
        inner_content = memref_str[start:i - 1]
    else:
        inner_content = memref_str[start:]

    # 提取地址空间
    mem_loc = MemLoc.GM  # 默认值
    addr_space_match = re.search(r'#hivm\.address_space<(\w+)>', memref_str)
    if addr_space_match:
        mem_loc = hivm_mem_to_memloc(addr_space_match.group(1))

    # 从 inner_content 中提取形状和数据类型部分
    # 格式: dim1xdim2x...xdtype, ...其他属性...
    # 需要找到第一个不在嵌套<>内的逗号
    shape_dtype_part = inner_content
    depth = 0
    for idx, ch in enumerate(inner_content):
        if ch == '<':
            depth += 1
        elif ch == '>':
            depth -= 1
        elif ch == ',' and depth == 0:
            shape_dtype_part = inner_content[:idx]
            break

    # 解析形状和数据类型
    # 格式: dim1xdim2x...xdtype
    parts = shape_dtype_part.split('x')

    # 最后一部分是数据类型
    dtype_str = parts[-1].strip()
    dtype = parse_dtype(dtype_str)

    # 前面的部分是形状
    shape = _parse_memref_shape(parts)

    # 解析stride和offset
    strides, offset = _parse_strides_and_offset(memref_str)

    return MemRefInfo(
        shape=shape,
        dtype=dtype,
        mem_loc=mem_loc,
        strides=strides,
        offset=offset
    )


def parse_for_loop(lines: list[str], start_idx: int) -> Optional[ForLoopInfo]:
    """
    解析scf.for循环

    格式示例:
    scf.for %arg11 = %6 to %c2048_i32 step %c20_i32 : i32 {
      ...
    }

    或带iter_args:
    scf.for %arg12 = %c0_i32 to %c1024_i32 step %c32_i32 iter_args(%arg13 = %c0_i32, %arg14 = %c0_i32) -> (i32, i32) : i32 {
      ...
    }

    Args:
        lines: MLIR代码行列表
        start_idx: 循环开始的行索引

    Returns:
        ForLoopInfo对象，如果解析失败返回None
    """
    line = lines[start_idx].strip()

    # Match both statement loops and result-producing loops.  HiVM commonly
    # writes reductions as ``%results:3 = scf.for ... iter_args(...)``; losing
    # that prefix makes the adaptor flatten one loop iteration into its parent.
    for_match = re.match(
        r'(?:(%[\w.-]+(?::\d+)?)\s*=\s*)?scf\.for\s+'
        r'(\S+)\s*=\s*(\S+)\s+to\s+(\S+)\s+step\s+(\S+)',
        line
    )
    if not for_match:
        return None

    result_vars = _expand_ssa_results(for_match.group(1) or '')
    iter_var = for_match.group(2)
    lower_bound = for_match.group(3)
    upper_bound = for_match.group(4)
    step = for_match.group(5)

    # 解析iter_args
    iter_args = []
    iter_arg_inits = []
    iter_args_match = re.search(r'iter_args\(([^)]+)\)', line)
    if iter_args_match:
        iter_args_str = iter_args_match.group(1)
        # 解析每个iter_arg
        for arg_pair in iter_args_str.split(','):
            arg_pair = arg_pair.strip()
            if '=' in arg_pair:
                arg_name, init_value = (item.strip() for item in arg_pair.split('=', 1))
                iter_args.append(arg_name)
                iter_arg_inits.append(init_value)

    # 查找循环体
    brace_count = 0
    body_lines = []
    end_idx = start_idx

    for i in range(start_idx, len(lines)):
        current_line = lines[i]
        brace_count += current_line.count('{') - current_line.count('}')

        if i > start_idx:
            body_lines.append(current_line)

        if brace_count == 0 and i > start_idx:
            end_idx = i
            break

    # 移除最后的 '}'
    if body_lines and body_lines[-1].strip().startswith('}'):
        body_lines = body_lines[:-1]

    return ForLoopInfo(
        iter_var=iter_var,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        step=step,
        iter_args=iter_args,
        iter_arg_inits=iter_arg_inits,
        result_vars=result_vars,
        body_lines=body_lines,
        end_line_idx=end_idx
    )


def parse_func_def(lines: list[str], start_idx: int) -> Optional[FuncInfo]:
    """
    解析func.func函数定义

    格式示例:
    func.func @_attn_fwd_mix_aic(%arg0: i64 {...}, ...) attributes {...} {

    Args:
        lines: MLIR代码行列表
        start_idx: 函数开始的行索引

    Returns:
        FuncInfo对象，如果解析失败返回None
    """
    line = lines[start_idx].strip()

    # 匹配func.func语句
    func_match = re.match(r'func\.func(?:\s+private)?\s+@([\w.$-]+)\s*\(([^)]*)\)', line)
    if not func_match:
        return None

    func_name = func_match.group(1)
    args_str = func_match.group(2)

    # 解析参数。memref/向量类型自身含逗号，必须在顶层拆分。
    args = []
    for arg_text in _split_top_level_csv(args_str):
        arg_match = re.match(r'(%[\w.-]+):\s*(.*)$', arg_text.strip())
        if not arg_match:
            continue
        arg_name, arg_type = arg_match.groups()
        arg_type = re.sub(r'\s+\{[^{}]*\}\s*$', '', arg_type).strip()
        args.append((arg_name, arg_type, {}))

    # 解析属性
    attrs = {}
    attrs['private'] = bool(re.match(r'func\.func\s+private\b', line))
    attrs['entry'] = 'hacc.entry' in line
    attrs_match = re.search(r'attributes\s*\{([^}]+)\}', line)
    if attrs_match:
        attrs_str = attrs_match.group(1)
        # 解析关键属性
        if 'AIC' in attrs_str:
            attrs['core_type'] = 'AIC'
        elif 'AIV' in attrs_str:
            attrs['core_type'] = 'AIV'
        vf_mode_match = re.search(r'hivm\.vf_mode\s*=\s*#hivm\.vf_mode<(\w+)>', attrs_str)
        if vf_mode_match:
            attrs['vf_mode'] = vf_mode_match.group(1)
        parallel_mode_match = re.search(r'parallel_mode\s*=\s*"([^"]+)"', attrs_str)
        if parallel_mode_match:
            attrs['parallel_mode'] = parallel_mode_match.group(1)
        if 'hivm.vector_function' in attrs_str:
            attrs['vector_function'] = True
        if 'no_inline' in attrs_str:
            attrs['no_inline'] = True

    # 确定核类型
    core_type = attrs.get('core_type', 'UNKNOWN')
    if 'hivm.func_core_type = #hivm.func_core_type<AIC>' in line:
        core_type = 'AIC'
    elif 'hivm.func_core_type = #hivm.func_core_type<AIV>' in line:
        core_type = 'AIV'

    # 外部声明没有函数体。不能把下一条声明/入口误当作其正文。
    if not line.rstrip().endswith('{'):
        attrs['declaration'] = True
        return FuncInfo(
            name=func_name,
            args=args,
            attrs=attrs,
            core_type=core_type,
            body_lines=[],
            end_line_idx=start_idx,
        )

    # 查找函数体
    brace_count = 0
    body_lines = []
    end_idx = start_idx

    for i in range(start_idx, len(lines)):
        current_line = lines[i]
        brace_count += current_line.count('{') - current_line.count('}')

        if i > start_idx:
            body_lines.append(current_line)

        if brace_count == 0 and i > start_idx:
            end_idx = i
            break

    # 移除最后的 '}'
    if body_lines and body_lines[-1].strip().startswith('}'):
        body_lines = body_lines[:-1]

    return FuncInfo(
        name=func_name,
        args=args,
        attrs=attrs,
        core_type=core_type,
        body_lines=body_lines,
        end_line_idx=end_idx,
    )


def extract_hivm_instruction(line: str) -> Optional[tuple[str, str]]:
    """
    从一行MLIR代码中提取HIVM指令

    Args:
        line: MLIR代码行

    Returns:
        (指令名, 完整指令字符串) 元组，如果不是HIVM指令返回None
    """
    line = line.strip()

    # 匹配hivm.hir.xxx指令（使用search因为指令可能不在行首，如 %var = hivm.hir.xxx）
    hivm_match = re.search(r'(hivm\.hir\.\w+(?:\s*<[^>]+>)?)', line)
    if hivm_match:
        op_name = hivm_match.group(1).split()[0] if ' ' in hivm_match.group(1) else hivm_match.group(1)
        # 处理带参数的指令如 vreduce <max>
        if 'vreduce' in op_name and '<' in line:
            reduce_match = re.search(r'vreduce\s*<(\w+)>', line)
            if reduce_match:
                op_name = f'hivm.hir.vreduce<{reduce_match.group(1)}>'
        return (op_name, line)

    return None


def parse_instruction_operands(line: str) -> tuple[list[str], list[str], dict]:
    """
    解析指令的操作数

    格式示例:
    hivm.hir.load ins(%src : memref<...>) outs(%dst : memref<...>)
    hivm.hir.mmadL1 {...} ins(%a, %b, %c : ...) outs(%d : ...)

    Args:
        line: 指令行

    Returns:
        (输入操作数列表, 输出操作数列表, 属性字典)
    """
    inputs = []
    outputs = []
    attrs = {}

    # 解析ins部分
    ins_match = re.search(r'ins\(([^)]+)\)', line)
    if ins_match:
        ins_str = ins_match.group(1)
        # 提取操作数名称
        inputs = re.findall(_VF_SSA_TOKEN, ins_str)

    # 解析outs部分
    outs_match = re.search(r'outs\(([^)]+)\)', line)
    if outs_match:
        outs_str = outs_match.group(1)
        outputs = re.findall(_VF_SSA_TOKEN, outs_str)

    # 解析属性（花括号内的内容）
    attrs_match = re.search(r'\{([^}]+)\}', line)
    if attrs_match:
        attrs_str = attrs_match.group(1)
        # 简单解析属性
        for attr_pair in attrs_str.split(','):
            if '=' in attr_pair:
                key, value = attr_pair.split('=', 1)
                attrs[key.strip()] = value.strip()

    return inputs, outputs, attrs


def _extract_operand_types(types_part):
    # 提取类型（需要处理嵌套括号）
    types = []
    i = 0
    while i < len(types_part):
        # 跳过空白和逗号
        while i < len(types_part) and types_part[i] in ' ,':
            i += 1
        if i >= len(types_part):
            break

        # 检测类型开始
        if types_part[i:i + 7] == 'memref<':
            depth = 1
            j = i + 7
            while j < len(types_part) and depth > 0:
                if types_part[j] == '<':
                    depth += 1
                elif types_part[j] == '>':
                    depth -= 1
                j += 1
            types.append(types_part[i:j])
            i = j
        elif types_part[i:i + 6] == 'tensor':
            # 处理 tensor<...> 类型
            depth = 1
            j = i + 7
            while j < len(types_part) and depth > 0:
                if types_part[j] == '<':
                    depth += 1
                elif types_part[j] == '>':
                    depth -= 1
                j += 1
            types.append(types_part[i:j])
            i = j
        elif types_part[i] in 'ifb':  # f32, i1, bf16, fp16, etc.
            j = i
            while j < len(types_part) and types_part[j] not in ' ,':
                j += 1
            types.append(types_part[i:j])
            i = j
        elif types_part[i:i + 5] == 'index':
            types.append('index')
            i += 5
        elif types_part[i:i + 2] == 'i1' or types_part[i:i + 2] == 'i8':
            j = i
            while j < len(types_part) and types_part[j] not in ' ,':
                j += 1
            types.append(types_part[i:j])
            i = j
        elif types_part[i] == 'i' or types_part[i] == 'u':
            # i32, i64, u8, etc.
            j = i
            while j < len(types_part) and types_part[j] not in ' ,':
                j += 1
            types.append(types_part[i:j])
            i = j
        else:
            i += 1
    return types


def parse_operand_types(section: str) -> list[tuple[str, str]]:
    """
    解析ins/outs部分中的变量-类型对

    格式示例:
    ins(%var1, %var2 : type1, type2)
    ins(%var1 : type1, %var2 : type2)

    Args:
        section: ins(...)或outs(...)中的内容

    Returns:
        [(变量名, 类型字符串)] 列表
    """
    section = section.strip()

    # 分离变量和类型（以第一个不在嵌套括号内的 : 为分隔符）
    colon_idx = -1
    depth = 0
    for i, c in enumerate(section):
        if c in '<([{':
            depth += 1
        elif c in '>)\\]}':
            depth -= 1
        elif c == ':' and depth == 0:
            colon_idx = i
            break

    if colon_idx == -1:
        # 没有类型信息，只提取变量名
        return [(var, None) for var in re.findall(_VF_SSA_TOKEN, section)]

    vars_part = section[:colon_idx].strip()
    types_part = section[colon_idx + 1:].strip()

    # 提取变量名
    var_names = re.findall(_VF_SSA_TOKEN, vars_part)

    types = _extract_operand_types(types_part)

    # 配对变量和类型
    result = []
    for idx, var in enumerate(var_names):
        if idx < len(types):
            result.append((var, types[idx]))
        else:
            result.append((var, None))

    return result


def extract_operand_type_pairs(line: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    从指令行中提取输入和输出的变量-类型对

    Args:
        line: 指令行

    Returns:
        (输入变量-类型对列表, 输出变量-类型对列表)
    """
    input_pairs = []
    output_pairs = []

    # 解析ins部分
    ins_match = re.search(r'ins\(([^)]+)\)', line)
    if ins_match:
        input_pairs = parse_operand_types(ins_match.group(1))

    # 解析outs部分
    outs_match = re.search(r'outs\(([^)]+)\)', line)
    if outs_match:
        output_pairs = parse_operand_types(outs_match.group(1))

    return input_pairs, output_pairs


def parse_constant(line: str) -> Optional[tuple[str, any, str]]:
    """
    解析arith.constant指令

    格式示例:
    %c3_i64 = arith.constant 3 : i64
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32

    Args:
        line: MLIR代码行

    Returns:
        (变量名, 值, 类型) 元组，如果不是constant指令返回None
    """
    import struct

    line = line.strip()

    const_match = re.match(r'(%[\w-]+)\s*=\s*arith\.constant\s+([-\d]+)\s*:\s*(\w+)', line)
    if const_match:
        var_name = const_match.group(1)
        value_str = const_match.group(2)
        dtype_str = const_match.group(3)

        # 转换值
        if dtype_str.startswith('i') or dtype_str.startswith('u'):
            value = int(value_str)
        elif dtype_str.startswith('f'):
            # 处理十六进制浮点数表示 (如 0xFF800000)
            if value_str.startswith('0x') or value_str.startswith('0X'):
                # 将十六进制转换为整数，然后解释为浮点数
                int_bits = int(value_str, 16)
                if dtype_str == 'f32':
                    value = struct.unpack('!f', struct.pack('!I', int_bits))[0]
                elif dtype_str == 'f16':
                    value = struct.unpack('!e', struct.pack('!H', int_bits))[0]
                else:
                    value = float(int_bits)
            else:
                value = float(value_str)
        elif dtype_str == 'bool':
            value = value_str == 'true'
        else:
            value = value_str

        return (var_name, value, dtype_str)
    elif 'arith.constant true' in line:
        pattern = r'^(%\w+)\s*=\s*.*?(true|false)$'

        # 执行正则匹配
        match = re.match(pattern, line.strip())
        if match:
            var_name = match.group(1)
            value = 1 if match.group(2) == 'true' else 0
            dtype_str = 'bool'
            return (var_name, value, dtype_str)

    return None


def parse_value_assignment(line: str) -> Optional[tuple[str, str]]:
    """
    解析值赋值语句

    格式示例:
    %0 = arith.muli %arg8, %arg9 : i32
    %view = memref.view %arg2[%8][] : ...

    Args:
        line: MLIR代码行

    Returns:
        (变量名, 表达式) 元组，如果不是赋值语句返回None
    """
    line = line.strip()

    assign_match = re.match(r'(%\w+)\s*=\s*(.+)$', line)
    if assign_match:
        var_name = assign_match.group(1)
        expr = assign_match.group(2).strip()
        return (var_name, expr)

    return None


@dataclass
class ArithOpInfo:
    """算术操作信息"""
    op_name: str  # 操作名 (如 'arith.addi', 'arith.muli')
    result_var: str  # 结果变量名
    operands: list[str]  # 操作数变量名列表
    dtype: str  # 数据类型 (如 'i32', 'f32')
    raw_line: str  # 原始行


def parse_arith_operation(line: str) -> Optional[ArithOpInfo]:
    """
    解析arith操作语句

    格式示例:
    %75 = arith.addi %arg13, %c32_i32 : i32
    %0 = arith.muli %arg8, %arg9 : i32
    %56 = arith.addi %arg16, %c32_i32 : i32

    Args:
        line: MLIR代码行

    Returns:
        ArithOpInfo对象，如果不是arith操作返回None
    """
    line = line.strip()

    # ``affine.apply`` is lowered by A5 HiVM into scalar address/loop-control
    # arithmetic. It has no trailing result type in the textual form, but its
    # result is always ``index``. Keep it as a scalar timing event instead of
    # silently dropping a potentially scalar-bound instruction sequence.
    affine_match = re.match(r'(%\w+)\s*=\s*(affine\.(?:apply|min|max))\s+(.+)$', line)
    if affine_match:
        return ArithOpInfo(
            op_name=affine_match.group(2),
            result_var=affine_match.group(1),
            operands=re.findall(_VF_SSA_TOKEN, affine_match.group(3)),
            dtype='index',
            raw_line=line,
        )

    # 匹配 %var = arith.xxx operand1, operand2, ... : type 格式
    # 注意：操作数可能有多个，用逗号分隔
    pattern = r'(%\w+)\s*=\s*(arith\.\w+)\s+(.+?)\s*:\s*(\w+)'
    match = re.match(pattern, line)
    if not match:
        return None

    result_var = match.group(1)
    op_name = match.group(2)
    operands_str = match.group(3)
    # Cast operations spell both source and destination types after the colon,
    # e.g. ``: i32 to f32``. The last type is the result type.
    type_tokens = re.findall(r'\b(?:index|[if]\d+)\b', line[match.start(4):])
    dtype = type_tokens[-1] if type_tokens else match.group(4)

    # 提取操作数变量名
    operands = re.findall(_VF_SSA_TOKEN, operands_str)

    return ArithOpInfo(
        op_name=op_name,
        result_var=result_var,
        operands=operands,
        dtype=dtype,
        raw_line=line
    )


def get_arith_op_tile_code(op_name: str) -> tuple[str, str]:
    """
    从arith操作名获取对应的指令名和原始操作名

    arith. 开头的操作是 Scalar 操作，在 AIC_S 或 AIV_S 上执行

    Args:
        op_name: arith操作名 (如 'arith.addi', 'arith.muli')

    Returns:
        (指令名, 原始操作名) 元组
        指令名对应 TileOpCode 枚举值
    """
    # 所有 arith 操作都映射到 SCALAR_OP
    # 具体的操作类型保存在 raw_inst_name 中供参考
    arith_ops = [
        'arith.addi', 'arith.addf',
        'arith.muli', 'arith.mulf', 'arith.mulsi',
        'arith.subi', 'arith.subf',
        'arith.divsi', 'arith.divui', 'arith.divf',
        'arith.remsi', 'arith.remui',
        'arith.extsi', 'arith.extui', 'arith.extf',
        'arith.trunci', 'arith.truncf',
        'arith.cmpi', 'arith.cmpf',
        'arith.select',
        'arith.index_cast', 'arith.index_castui',
        'arith.minsi', 'arith.maxsi', 'arith.minf', 'arith.maxf',
        'arith.andi', 'arith.ori', 'arith.xori',
        'arith.shli', 'arith.shrsi', 'arith.shrui',
        'arith.negf', 'arith.sitofp', 'arith.ceildivui', 'arith.minui',
        'affine.apply', 'affine.min', 'affine.max',
    ]
    if op_name in arith_ops:
        return ('SCALAR_OP', op_name)
    return ('UNKNOWN', op_name)


@dataclass
class SyncFlagInfo:
    """同步标志指令信息"""
    op_type: str  # 'set_flag', 'wait_flag', 'sync_block_set', 'sync_block_wait', 'pipe_barrier'
    src_pipe: str = ""  # 源流水线
    dst_pipe: str = ""  # 目标流水线
    event_id: str = ""  # 事件ID (可能是变量如 %17 或常量如 EVENT_ID0)
    core_type: str = ""  # 核类型 (CUBE, VECTOR)
    flag: str = ""  # sync_block 的 flag 编号


def parse_sync_flag_instruction(line: str) -> Optional[SyncFlagInfo]:
    """
    解析同步标志指令

    格式示例:
    - hivm.hir.set_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID0>]
    - hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %17]
    - hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
    - hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 1
    - hivm.hir.pipe_barrier[<PIPE_V>]

    Args:
        line: MLIR代码行

    Returns:
        SyncFlagInfo对象，如果不是同步指令返回None
    """
    line = line.strip()

    # 解析 set_flag 和 wait_flag
    # 格式: hivm.hir.set_flag[<PIPE_src>, <PIPE_dst>, <EVENT_ID>] 或 hivm.hir.wait_flag[<PIPE_src>, <PIPE_dst>, %var]
    # 注意第三个参数可能是 <EVENT_ID0> 或 %17
    flag_match = re.match(
        r'hivm\.hir\.(set_flag|wait_flag)\[<(\w+)>,\s*<(\w+)>,\s*(?:<(\w+)>|(%\w+))\]',
        line
    )
    if flag_match:
        event_id = flag_match.group(4) if flag_match.group(4) else flag_match.group(5)
        return SyncFlagInfo(
            op_type=flag_match.group(1),
            src_pipe=flag_match.group(2),
            dst_pipe=flag_match.group(3),
            event_id=event_id
        )

    # 解析 sync_block_set 和 sync_block_wait
    # 格式: hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
    sync_block_match = re.match(
        r'hivm\.hir\.(sync_block_set|sync_block_wait)\[<(\w+)>,\s*<(\w+)>,\s*<(\w+)>\]\s*flag\s*=\s*(\d+|%\w+)',
        line
    )
    if sync_block_match:
        return SyncFlagInfo(
            op_type=sync_block_match.group(1),
            core_type=sync_block_match.group(2),
            src_pipe=sync_block_match.group(3),
            dst_pipe=sync_block_match.group(4),
            flag=sync_block_match.group(5)
        )

    # 解析 pipe_barrier
    # 格式: hivm.hir.pipe_barrier[<PIPE_V>] 或 hivm.hir.pipe_barrier[<PIPE_ALL>]
    barrier_match = re.match(
        r'hivm\.hir\.pipe_barrier\[<(\w+)>\]',
        line
    )
    if barrier_match:
        return SyncFlagInfo(
            op_type='pipe_barrier',
            src_pipe=barrier_match.group(1)
        )

    return None
