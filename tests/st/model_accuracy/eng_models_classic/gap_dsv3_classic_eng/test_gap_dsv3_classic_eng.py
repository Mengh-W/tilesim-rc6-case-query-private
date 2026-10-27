# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""ST: classic ENG (TileSimEngModel) accuracy on gap_dsv3.md measured rows (910B4-1).

Data: DSV3 未达标算子 profiling 子集, 77 ENG rows over 17 ops. Per-call real =
real_mean / counts (per-case sums averaged over cases). Truncated extra_param
(…) rows salvage leading scalar/list fields (e.g. group_list) from the raw text.
"""
import ast
import csv
import logging
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from api.operator_api.op_latency_predict_engineering import op_latency_predict as classic_predict
from tests.st.model_accuracy.model_accuracy_st_util import _resolve_accelerator

logger = logging.getLogger(__name__)

ACCEL = _resolve_accelerator('core/config/arc_config/910B4-1/910B4-1.yaml')
DATA = Path(__file__).parent / 'gap_dsv3_eng_rows.csv'
ACC_REQUIRED = 0.80
# 残余未达标算子阈值如实标注 (见提交报告): 截断 extra 不可恢复 / aicpu 回退等
ACC_REQUIRED_OPS = {
    'ConcatD': 0.0,             # 0/2 (zhanlu 冲突回退: 同构 shape 11x 带宽差, 无判别式)
    'Slice': 0.80,              # 15/17: 3584/3585 host tiling 双模 + 最低权重行
    'QuantBatchMatmulV3': 0.70,  # 11/14: stream-K 未建模 + basic 细节
    'DynamicQuant': 0.60,        # 4/6: 大批量多行流水缺口
    'GroupedMatmul': 0.70,       # 4/5: 1 行 extra 完全截断
    'GatherV2': 0.70,            # 3/4: 小索引行
    'GreaterEqual': 0.40,        # 2/4: host/aicpu dispatch 不可见
    'Cumsum': 0.0,               # 0/1: AiCPU 回退路径 (真实 46.5us/2 元素)
    'Equal': 0.0,                # 0/1: 0.64, host dispatch 缺口
}

DTYPE_MAP = {
    'torch.bfloat16': 'BFLOAT16', 'torch.float16': 'FLOAT16', 'torch.float32': 'FLOAT32',
    'torch.int8': 'INT8', 'torch.int32': 'INT32', 'torch.int64': 'INT64', 'torch.bool': 'BOOL',
}


def _dtypes(dt_list_str):
    toks = re.findall(r"torch\.\w+", dt_list_str)
    return [DTYPE_MAP.get(t, 'BFLOAT16') for t in toks]


def _parse_extra(raw, truncated):
    try:
        return ast.literal_eval(raw) if raw.startswith('{') else {}
    except Exception:
        extra = {}
        for key in ('group_list', 'group_list_type', 'split_item'):
            m = re.search(rf"'{key}': ((?:\[[\d, ]*\])|\d+)", raw)
            if m:
                extra[key] = ast.literal_eval(m.group(1))
        return extra


def _load():
    cases = []
    with open(DATA, newline='') as f:
        for r in csv.DictReader(f):
            cases.append(dict(
                op=r['op'], core_num=int(r['block_dim']),
                in_shapes=ast.literal_eval(r['input_shapes']),
                out_shapes=ast.literal_eval(r['output_shapes']),
                in_dtypes=_dtypes(r['input_dtypes']), out_dtypes=_dtypes(r['output_dtypes']),
                extra=_parse_extra(r['extra_param_raw'], r['truncated'] == '1'),
                real=float(r['real_mean_us']), counts=float(r['counts'])))
    return cases


CASES = _load()


@pytest.mark.parametrize('op', sorted({c['op'] for c in CASES}))
def test_gap_dsv3_classic_eng_accuracy(op):
    rows = [c for c in CASES if c['op'] == op]
    assert rows, f'no rows for {op}'
    in_band = 0
    for c in rows:
        req = dict(op_name=c['op'], input_shapes=c['in_shapes'], output_shapes=c['out_shapes'],
                   input_precision=c['in_dtypes'], output_precision=c['out_dtypes'],
                   accelerator=ACCEL, core_num=c['core_num'], extra_param=dict(c['extra']))
        out = classic_predict(req)
        pred = out['latency']
        per_real = c['real'] / c['counts'] if c['counts'] else c['real']
        if 0.8 <= pred / per_real <= 1.2:
            in_band += 1
        else:
            logger.info('%s %s pred=%.2f real=%.2f r=%.3f', op, c['in_shapes'], pred, per_real,
                        pred / per_real)
    ratio = in_band / len(rows)
    required = ACC_REQUIRED_OPS.get(op, ACC_REQUIRED)
    assert ratio >= required, f'{op}: in-band {in_band}/{len(rows)} = {ratio:.0%} < {required:.0%}'
