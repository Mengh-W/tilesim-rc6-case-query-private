"""Guard native instruction coverage and remaining backend gaps."""
import ast
from collections import Counter
from pathlib import Path

import pytest



ROOT = Path(__file__).resolve().parents[4]


def test_a5_placeholders_only_describe_remaining_backend_gaps():
    pytest.importorskip('vfsimulator')
    from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG as catalog

    found = Counter()
    for path in (ROOT / 'ops/eng').glob('*/a5/*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != 'vplaceholder':
                continue
            attrs = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords
                     if isinstance(kw.value, ast.Constant)}
            source = attrs['source_op']
            found[source] += 1
            if attrs.get('required_opcodes') in {'VBS32,VMS4V2', 'VMS4V2'}:
                assert catalog.lookup('VBS32') is None
                assert catalog.lookup('VMS4V2') is None
            elif source == 'VDIV_UINT32':
                assert 'uint32' not in catalog.lookup('VDIV').forms
            else:
                assert source == 'CLEAR_SPR_AR', (path, node.lineno, attrs)
                assert catalog.lookup('CLEAR_SPR_AR') is None
                # The supported squeeze/store instructions must still be native;
                # the placeholder is only the missing implicit AR state setup.
                assert catalog.lookup('VSQZ') is not None
                assert catalog.lookup('VSTUR') is not None
    assert found['VDIV_UINT32'] > 0 and found['CLEAR_SPR_AR'] > 0
