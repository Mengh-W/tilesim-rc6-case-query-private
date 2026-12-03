"""Numerical checks of the actual DSL VF bodies, independent of timing results.

The runtime interprets logical UB rows; these numerical tests do not validate
VSSTB's physical NZ layout. No simulator prediction is used as a reference.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.ut.ops.engineering_model.test_add_rms_norm_vf_alignment import VectorRuntime


class AttentionRuntime(VectorRuntime):
    @staticmethod
    def allocate(shape, dtype, **kwargs):
        if dtype == 'bool':
            return np.zeros(256, dtype=bool)
        return VectorRuntime.allocate(shape, dtype, **kwargs)

    @staticmethod
    def pset_b16(dst, *, pattern):
        dst[:] = False
        dst[:64 if pattern == 'PAT_H' else 128] = True

    @staticmethod
    def plt(dst, count, *, form):
        mask, remaining = dst
        lanes = 64 if form == 'b32' else 128
        mask[:] = False
        mask[:min(lanes, count.value)] = True
        remaining.value = max(count.value - lanes, 0)

    @staticmethod
    def vlds(dst, src, *, catalog_mode=None):
        values = src.reshape(-1)
        if catalog_mode == 'DINTLV_B32':
            dst[0][:] = values[::2]
            dst[1][:] = values[1::2]
        elif catalog_mode == 'BRC_B32':
            dst[:] = values[0]
        else:
            dst[:min(dst.size, values.size)] = values[:dst.size]

    @staticmethod
    def vsts(dst, src, mask=None, **kwargs):
        n = min(dst.size, src.size)
        indices = np.arange(n) if mask is None else np.flatnonzero(mask[:n])
        dst.flat[indices] = src[indices]

    vsstb = vsts

    @staticmethod
    def vstui(dst, src, *, count, **kwargs):
        dst.flat[:count] = src[:count]

    vstai = staticmethod(lambda *args, **kwargs: None)

    @staticmethod
    def vmuls(dst, src, *, scalar, predicate):
        mask = predicate[:dst.size]
        dst[mask] = src[mask] * scalar

    @staticmethod
    def vdup(dst, value=None, *, scalar=None, predicate=None, **kwargs):
        dst[:] = scalar if value is None else value[0]

    @staticmethod
    def vsel(dst, a, b, mask):
        dst[:] = np.where(mask[:dst.size], a, b)

    @staticmethod
    def vmax(dst, a, b, mask):
        m = mask[:dst.size]
        dst[m] = np.maximum(a[m], b[m])

    @staticmethod
    def vcmax(dst, src, mask):
        dst[0] = src[mask[:src.size]].max()

    @staticmethod
    def vcadd(dst, src, mask):
        dst[0] = src[mask[:src.size]].sum(dtype=np.float32)

    @staticmethod
    def vexpdif(dst, a, b, mask=None):
        m = np.ones(dst.size, bool) if mask is None else mask[:dst.size]
        dst[m] = np.exp(a[m] - b[m])

    @staticmethod
    def vadd(dst, a, b, mask=None):
        m = np.ones(dst.size, bool) if mask is None else mask[:dst.size]
        dst[m] = a[m] + b[m]

    @staticmethod
    def vmul(dst, a, b, mask=None):
        m = np.ones(dst.size, bool) if mask is None else mask[:dst.size]
        dst[m] = a[m] * b[m]

    @staticmethod
    def vdiv(dst, a, b, mask=None):
        m = np.ones(dst.size, dtype=bool) if mask is None else mask[:dst.size]
        dst[m] = a[m] / b[m]

    @staticmethod
    def vcvt_f32_to_f16(dst, src, mask, *, part=0, **kwargs):
        dst[:] = 0
        i = np.flatnonzero(mask[:64])
        dst[2 * i + part] = src[i].astype(np.float16)

    @staticmethod
    def vcvt_f32_to_bf16(dst, src, mask, *, part=0, **kwargs):
        dst[:] = 0
        i = np.flatnonzero(mask[:64])
        bits = src[i].astype(np.float32).view(np.uint32)
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        dst[2 * i + part] = bits.view(np.float32)

    @staticmethod
    def vdintlv(dst, a, b, **kwargs):
        joined = np.concatenate((a, b))
        dst[0][:], dst[1][:] = joined[::2], joined[1::2]

    @staticmethod
    def vor(dst, a, b, mask, **kwargs):
        # Cast part=0/1 zeroes the complementary lanes, so bitwise OR merges
        # disjoint values. Assert this condition rather than approximating OR.
        assert not np.any((a != 0) & (b != 0))
        dst[:] = a + b


def run_task_vfs(path, task_name, env, vf_names=None):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    task = next(n for n in ast.walk(tree) if isinstance(n, ast.With)
                and isinstance(n.items[0].context_expr, ast.Call)
                and ast.unparse(n.items[0].context_expr.func) == 'T.task'
                and ast.literal_eval(n.items[0].context_expr.args[0]) == task_name)

    def select(nodes):
        result = []
        for node in nodes:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                if ast.unparse(node.value.func) in {'T.alloc.reg', 'T.scalar'}:
                    result.append(node)
            elif isinstance(node, ast.If):
                body = select(node.body)
                other = select(node.orelse)
                if body or other:
                    result.append(ast.If(test=node.test, body=body or [ast.Pass()], orelse=other))
            elif isinstance(node, ast.With) and ast.unparse(node.items[0].context_expr.func) == 'T.vf':
                name = next(ast.literal_eval(k.value) for k in node.items[0].context_expr.keywords if k.arg == 'vf_id')
                if vf_names is None or name in vf_names:
                    result.append(node)
            elif isinstance(node, ast.For):
                # Outer task loops select an invocation; VF-internal loops are
                # retained in the With body and executed normally.
                result.extend(select(node.body))
        return result

    module = ast.fix_missing_locations(ast.Module(body=select(task.body), type_ignores=[]))
    exec(compile(module, str(path), 'exec'), env)


@pytest.mark.parametrize('columns', [32, 64, 65, 96, 128])
@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('update', [False, True])
def test_sfa_row_reduction_tail_and_online_state(columns, dtype, update):
    rt = AttentionRuntime()
    rng = np.random.default_rng(27)
    score = rng.normal(size=(3, 128)).astype(np.float32)
    score[:, :columns] += np.arange(3)[:, None] * 3
    # Poison inactive input lanes; correct tail masks must exclude them.
    score[:, columns:] = 1000
    old_max = np.array([[-1.], [2.], [5.]], dtype=np.float32)
    old_sum = np.array([[2.], [3.], [4.]], dtype=np.float32)
    env = dict(T=rt, C_TYPE=dtype, V_TYPE='float32', IS_FP16=int(dtype == 'float16'),
               vec_len=64, lane_count=3, k_count=columns, G_TILE=64, BLOCK_N=128,
               score_ub=score.copy(), prev_max=old_max.copy(), prev_sum=old_sum.copy(),
               SM_SCALE=.125)
    for name in ('max_ub', 'sum_ub', 'rescale_ub', 'block_max_ub', 'block_sum_ub'):
        env[name] = np.zeros((64, 1), dtype=np.float32)
    env['prev_max'] = np.pad(old_max, ((0, 61), (0, 0)))
    env['prev_sum'] = np.pad(old_sum, ((0, 61), (0, 0)))
    # State pipe reads and writes refer to the same allocation.
    env['max_state_pipe'] = env['max_ub']
    env['sum_state_pipe'] = env['sum_ub']
    env['rescale_pipe'] = env['rescale_ub']
    if update:
        env['max_state_pipe'][:3] = old_max
        env['sum_state_pipe'][:3] = old_sum
    env['probability_ub'] = np.zeros((3, 128), dtype=np.float16 if dtype == 'float16' else np.float32)
    path = Path(__file__).resolve().parents[4] / 'ops/eng/sparse_flash_attention/a5/dsl.py'
    run_task_vfs(path, 'sfa_softmax_next' if update else 'sfa_softmax_first', env)
    scaled = score[:, :columns] * .125
    maximum = scaled.max(axis=1, keepdims=True)
    if update:
        maximum = np.maximum(maximum, old_max)
    probability = np.exp(scaled - maximum)
    expected_sum = probability.sum(axis=1, keepdims=True)
    if update:
        rescale = np.exp(old_max - maximum)
        expected_sum += rescale * old_sum
        np.testing.assert_allclose(env['rescale_ub'][:3], rescale, rtol=2e-6)
    np.testing.assert_allclose(env['max_ub'][:3], maximum, rtol=2e-6)
    np.testing.assert_allclose(env['sum_ub'][:3], expected_sum, rtol=2e-6)
    np.testing.assert_allclose(env['probability_ub'][:, :columns], probability, rtol=.004, atol=1e-5)


class LightningRuntime(AttentionRuntime):
    @staticmethod
    def bits(value):
        return value.view(np.uint32) if value.dtype == np.float32 else value

    @staticmethod
    def pset_b8(dst, *, pattern):
        dst[:] = True

    @staticmethod
    def vbr(dst, value, **kwargs):
        dst[:] = value.value

    vmov = staticmethod(lambda dst, src: np.copyto(dst, src))

    @staticmethod
    def pand(dst, a, b, mask):
        dst[:] = a & b & mask

    def vlds(self, dst, src, *, catalog_mode=None, **kwargs):
        if catalog_mode == 'DINTLV_B16':
            halfwords = src.reshape(-1).view(np.uint16)
            dst[0][:] = halfwords[::2].copy().view(np.uint8)
            dst[1][:] = halfwords[1::2].copy().view(np.uint8)
        elif catalog_mode == 'BRC_B8':
            dst[:] = int(src.flat[0]) * 0x01010101
        else:
            super().vlds(dst, src, catalog_mode=catalog_mode)

    def vsts(self, dst, *args, catalog_mode=None, **kwargs):
        if catalog_mode == 'INTLV_B32':
            dst.flat[::2], dst.flat[1::2] = args[0], args[1]
        else:
            super().vsts(dst, *args, **kwargs)

    @staticmethod
    def vcvt_f16_to_f32(dst, src, mask):
        dst[:] = src[:64].astype(np.float32)

    vcvt_bf16_to_f32 = vcvt_f16_to_f32

    @staticmethod
    def vrelu(dst, src, mask):
        dst[:] = np.maximum(src, 0)

    @staticmethod
    def vmula(dst, acc, a, b, mask):
        dst[:] = acc + a * b

    @staticmethod
    def vselr(dst, src, indices, **kwargs):
        dst[:] = src[indices]

    def vcmp_eq(self, dst, a, b, mask, *, form):
        a = self.bits(a)
        b = self.bits(b)
        dst[:] = False
        if form == 'uint8':
            b = b.view(np.uint8)
        dst[:a.size] = (a == b) & mask[:a.size]

    def vcmp_gt(self, dst, a, b, mask, **kwargs):
        dst[:] = False
        dst[:a.size] = (self.bits(a) > self.bits(b)) & mask[:a.size]

    def vsel(self, dst, a, b, mask, **kwargs):
        self.bits(dst)[:] = np.where(mask[:dst.size], self.bits(a), self.bits(b))

    def vand(self, dst, a, b, mask, **kwargs):
        self.bits(dst)[:] = self.bits(a) & self.bits(b)

    def vxor(self, dst, a, b, mask, **kwargs):
        self.bits(dst)[:] = self.bits(a) ^ self.bits(b)

    @staticmethod
    def chistv2(dst, acc, src, mask, *, bin, **kwargs):
        start = 128 * int(bin[-1])
        increments = (src[mask[:src.size]][None, :] <= np.arange(start, start + 128)[:, None]).sum(axis=1)
        dst[:] = acc + increments

    @staticmethod
    def vcvt_u16_to_u32(dst, src, mask, *, part):
        dst[:] = src[part::2]


@pytest.mark.parametrize('stage', ['First', 'Second', 'Third', 'Last'])
def test_lightning_byte_histograms_match_unsigned_prefix_counts(stage):
    rng = np.random.default_rng(3510)
    values = rng.integers(0, 2**32, 512, dtype=np.uint32)
    values[:24] = 0xA5B6C700 + np.arange(24, dtype=np.uint32)
    bins = np.zeros((4, 256), np.uint32)
    bins[:3, 0] = [0xA5, 0xB6, 0xC7]
    env = dict(T=LightningRuntime(), Q_TYPE='float16', IS_FP16=1, SPARSE_COUNT=16,
               group_key_end=512, LARGE_K=0, RETURN_VALUES=0, SPARSE_ALIGN=64,
               trunk_start=0, trunk_end=512, radix_count=512, score_trunk_ub=values.reshape(1, -1),
               bins_ub=bins, histogram_ub=np.zeros(256, np.uint32))
    path = ROOT_PATH / 'ops/eng/lightning_indexer/a5/dsl.py'
    run_task_vfs(path, 'li_vector_topk', env, {'Histograms' + stage + 'VFImpl'})
    number = ['First', 'Second', 'Third', 'Last'].index(stage)
    selected = values.copy()
    for i in range(number):
        selected = selected[((selected >> (24 - 8 * i)) & 255) == bins[i, 0]]
    counts = np.bincount(((selected >> (24 - 8 * number)) & 255).astype(int), minlength=256)
    np.testing.assert_array_equal(env['histogram_ub'], np.cumsum(counts))


ROOT_PATH = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('stage,lane', [(1, 0), (0, 1)])
def test_lightning_weighted_scores_preserve_float_bits(dtype, stage, lane):
    rng = np.random.default_rng(86)
    # The tail group gives each lane one row. Each stage and query row has distinct data.
    scores = rng.normal(size=(2, 2, 8, 128)).astype(np.float32)
    weights = rng.uniform(-1, 1, (2, 2, 16)).astype(np.float32)
    if dtype == 'float16':
        weights = weights.astype(np.float16)
    else:
        weights = (weights.view(np.uint32) & 0xffff0000).view(np.float32)
    reduced = np.full((2, 2, 128), 0xfeedbeef, np.uint32)
    reference = reduced.copy()
    env = dict(T=LightningRuntime(), Q_TYPE=dtype, W_TYPE=dtype, IS_FP16=int(dtype == 'float16'), G=8, row=0,
               score_pipe=scores, weight_pipe=weights, reduced_pipe=reduced,
               stage=stage, kt=0, group_key_end=128,
               lane=lane)
    run_task_vfs(ROOT_PATH / 'ops/eng/lightning_indexer/a5/dsl.py', 'li_vector_reduce', env, {'MulWeightAndReduceSum'})
    expected = np.zeros(128, np.float32)
    for head in range(8):
        expected += np.maximum(scores[lane, stage, head], 0) * np.float32(weights[stage, 0, head])
    bits = expected.view(np.uint32)
    reference[stage, 0] = bits ^ np.where(bits & 0x80000000, np.uint32(0xffffffff), np.uint32(0x80000000))
    np.testing.assert_array_equal(reduced, reference)


@pytest.mark.parametrize('dtype,invalid_bits', [('float16', 0xfc00), ('bfloat16', 0xff80)])
@pytest.mark.parametrize('valid', [17, 127, 200])
def test_lightning_return_values_pad_only_invalid_tail(dtype, invalid_bits, valid):
    values = np.full((1, 256), 0x3c00, np.uint16)
    env = dict(T=LightningRuntime(), Q_TYPE=dtype, IS_FP16=int(dtype == 'float16'), RETURN_VALUES=1,
               SPARSE_COUNT=256, SPARSE_ALIGN=256, group_key_end=valid,
               invalid_start=valid // 16 * 16 + 64, values_ub=values)
    run_task_vfs(ROOT_PATH / 'ops/eng/lightning_indexer/a5/dsl.py', 'li_vector_topk', env,
                 {'PadInvalidValuesHead', 'PadInvalidValuesRest'})
    np.testing.assert_array_equal(values[0, :valid], 0x3c00)
    np.testing.assert_array_equal(values[0, valid:], invalid_bits)


class MoeGatherRuntime(AttentionRuntime):
    vbr = staticmethod(lambda dst, scalar, **kwargs: dst.fill(scalar.value))
    vmov = staticmethod(lambda dst, src: np.copyto(dst, src))

    @staticmethod
    def vci(dst, scalar, **kwargs):
        dst[:] = scalar.value + np.arange(dst.size)

    @staticmethod
    def allocate(shape, dtype, **kwargs):
        value = AttentionRuntime.allocate(shape, dtype, **kwargs)
        if value.dtype == np.float32:
            value[:] = np.nan  # Exposes omitted accumulator initialization.
        return value

    @staticmethod
    def vmax(dst, a, b, mask=None, *, predicate=None):
        m = (mask if predicate is None else predicate)[:dst.size]
        dst[m] = np.maximum(a[m], b[m])

    @staticmethod
    def vcmax(dst, src, mask=None, *, predicate=None):
        m = (mask if predicate is None else predicate)[:src.size]
        dst[0] = src[m].max()

    @staticmethod
    def vsub(dst, a, b, *, predicate):
        m = predicate[:dst.size]
        dst[m] = a[m] - b[m]

    @staticmethod
    def vexp(dst, src, *, predicate):
        m = predicate[:dst.size]
        dst[m] = np.exp(src[m])

    @staticmethod
    def vgather2(dst, src, indices, *, predicate, **kwargs):
        m = predicate[:dst.size]
        dst[~m] = 0  # VGATHER2 uses the source default ZEROING mask mode.
        dst[m] = src[indices[m]]

    @staticmethod
    def vadd(dst, a, b, mask=None, *, predicate=None):
        m = (mask if predicate is None else predicate)[:dst.size]
        dst[m] = a[m] + b[m]

    @staticmethod
    def vcadd(dst, src, mask=None, *, predicate=None):
        m = (mask if predicate is None else predicate)[:src.size]
        dst[0] = src[m].sum(dtype=np.float32)

    @staticmethod
    def vadds(dst, src, *, scalar, predicate):
        m = predicate[:dst.size]
        dst[m] = src[m] + scalar

    @staticmethod
    def vdiv(dst, a, b, mask=None, *, predicate=None):
        m = (mask if predicate is None else predicate)[:dst.size]
        dst[m] = a[m] / b[m]

    @staticmethod
    def vsts(dst, src, mask=None, *, predicate=None, **kwargs):
        AttentionRuntime.vsts(dst, src, mask if predicate is None else predicate)


@pytest.mark.parametrize('renorm', [0, 1])
def test_moe_large_k_gather_tail_and_normalization(renorm):
    from tests.ut.ops.engineering_model.test_moe_gating_topk_functional import _dict_op

    obj = _dict_op(experts=128, k=80, renorm=renorm)
    env = obj._dynamic_shape_assign()
    scores = np.linspace(.01, 1, 128, dtype=np.float32)
    indices = np.arange(127, -1, -1, dtype=np.int32)
    pairs = np.zeros(256, dtype=np.int32)
    pairs[1::2] = indices
    env.update(T=MoeGatherRuntime(), VL_FP32=64, dtype_x="float32", dtype_bias="float32", normLocal=scores, sortedPairs=pairs,
               yLocal=np.full(128, np.nan, np.float32), expertIdxLocal=np.full(128, -1, np.int32))
    run_task_vfs(ROOT_PATH / 'ops/eng/moe_gating_topk/a5/dsl.py', 'moe_gating_topk', env,
                 {'GatherOutComputeLargeK'})
    expected = scores[indices[:80]]
    if env['NEED_NORM']:
        expected = expected / (expected.sum() + env['EPSILON'])
    expected *= env['ROUTED_SCALING_FACTOR']
    np.testing.assert_allclose(env['yLocal'][:80], expected, rtol=2e-6)
    np.testing.assert_array_equal(env['expertIdxLocal'][:80], indices[:80])
    assert np.isnan(env['yLocal'][80:]).all()


@pytest.mark.parametrize('experts,groups', [(128, 1), (72, 9)])
@pytest.mark.parametrize('bias', [False, True])
def test_moe_softmax_padding_and_bias_are_separate_from_normalized_output(experts, groups, bias):
    from tests.ut.ops.engineering_model.test_moe_gating_topk_functional import _dict_op

    obj = _dict_op(experts=experts, group_count=groups, bias=bias)
    env = obj._dynamic_shape_assign()
    rng = np.random.default_rng(98)
    data = rng.normal(size=experts).astype(np.float32)
    bias_values = rng.normal(size=experts).astype(np.float32)
    width, valid = env['PER_GROUP_EXPERT_ALIGN'], env['PER_GROUP_EXPERT']
    x = np.full((groups, width), np.nan, np.float32)
    x[:, :valid] = data.reshape(groups, valid)
    b = np.zeros_like(x)
    b[:, :valid] = bias_values.reshape(groups, valid)
    size = x.size
    env.update(T=MoeGatherRuntime(), VL_FP32=64, dtype_x='float32', dtype_bias='float32',
               expertLoops=(size + 63) // 64, xLocal=x.ravel(), biasLocal=b.ravel(),
               normLocal=np.zeros(size, np.float32), scoreLocal=np.zeros(size, np.float32),
               indexLocal=np.zeros(size, np.int32), genericTmp=np.zeros(128, np.float32))
    run_task_vfs(ROOT_PATH / 'ops/eng/moe_gating_topk/a5/dsl.py', 'moe_gating_topk', env,
                 {'PadSoftMaxInput', 'SoftMaxGenericND', 'SoftMaxScore'})
    expected = np.exp(data - data.max())
    expected /= expected.sum()
    actual = env['normLocal'].reshape(groups, width)[:, :valid].ravel()
    np.testing.assert_allclose(actual, expected, rtol=2e-6)
    actual_score = env['scoreLocal'].reshape(groups, width)
    np.testing.assert_allclose(actual_score[:, :valid].ravel(), expected + (bias_values if bias else 0), rtol=2e-6, atol=1e-7)
    assert np.isneginf(actual_score[:, valid:]).all()


@pytest.mark.parametrize("task_name,vf_name", [
    ("sfa_update_single", "LastDivNewVF"),
    ("sfa_update_next", "FlashUpdateBasicVF"),
    ("sfa_update_last", "FlashUpdateLastBasicVF"),
])
def test_sfa_output_state_updates_and_normalization(task_name, vf_name):
    """Execute production VF bodies with shared state storage and tail rows."""
    rng = np.random.default_rng(73)
    partial = rng.normal(size=(3, 512)).astype(np.float32)
    previous = rng.normal(size=(3, 512)).astype(np.float32)
    rescale = np.array([[.25], [.5], [.75]], dtype=np.float32)
    total = np.array([[2.], [3.], [4.]], dtype=np.float32)
    env = dict(T=AttentionRuntime(), C_TYPE="float16", V_TYPE="float32",
               vec_len=64, lane_count=3, D=512, IS_FP16=1,
               partial_ub=partial, out_state_pipe=previous.copy(),
               rescale_pipe=rescale, sum_state_pipe=total,
               normalized_ub=np.full_like(partial, np.nan))
    path = Path(__file__).resolve().parents[4] / 'ops/eng/sparse_flash_attention/a5/dsl.py'
    run_task_vfs(path, task_name, env, vf_names={vf_name})
    if task_name == "sfa_update_single":
        expected = partial / total
        actual = env["normalized_ub"]
    elif task_name == "sfa_update_next":
        expected = previous * rescale + partial
        actual = env["out_state_pipe"]
    else:
        expected = (previous * rescale + partial) / total
        actual = env["normalized_ub"]
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
