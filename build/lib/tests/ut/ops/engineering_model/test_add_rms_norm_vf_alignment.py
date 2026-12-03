"""Execute the specialized DSL's vector arithmetic, independently of VF timing."""
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from core.arch import CustomHardwareTarget
from core.pipeline.basic_operator import OperatorInput
from ops.eng.rms_norm.a5 import EngRmsNormA5
from ops.eng.add_rms_norm.a5.operator import EngAddRmsNormA5
import ops.eng.add_rms_norm.a5.split_d as aligned


class VectorRuntime:
    """Logical lanes for the instruction subset used by this FP16 kernel.

    UNPK/PK change physical layout; arithmetic retains 64 logical FP32 lanes.
    This checks the DSL algorithm and pointer slices, not compiler or device ISA.
    """
    def __init__(self):
        self.alloc = SimpleNamespace(ub=self.allocate, reg=self.allocate)
        self.vinst = self
        self.compute = SimpleNamespace(
            data_copy_pad=self.data_copy_pad,
            view=lambda src, *, offsets, shape, **kw: src.reshape(shape),
        )
        self.stages = []

    @staticmethod
    def allocate(shape, dtype, **kwargs):
        return np.zeros(shape, dtype='float32' if dtype == 'bfloat16' else dtype)

    def task(self, *args, **kwargs):
        return nullcontext(0)

    def vf(self, *, vf_id, **kwargs):
        self.stages.append(vf_id)
        return nullcontext()

    @staticmethod
    def scalar(value, **kwargs):
        return SimpleNamespace(value=value)

    serial = staticmethod(range)
    min = staticmethod(min)
    max = staticmethod(max)
    ceildiv = staticmethod(lambda a, b: (a+b-1)//b)
    membar = staticmethod(lambda *args: None)

    @staticmethod
    def copy(src, dst):
        dst.flat[:] = src.reshape(-1)

    @staticmethod
    def data_copy_pad(src, *, dst, is_pad=False, right_padding=0, block_count=1, **kwargs):
        if block_count > 1:
            src_rows = src.reshape(block_count, -1)
            dst_rows = dst.reshape(block_count, -1)
            columns = min(src_rows.shape[1], dst_rows.shape[1])
            dst_rows[:, :columns] = src_rows[:, :columns]
            return
        dst.flat[:src.size] = src.reshape(-1)
        if is_pad:
            dst.flat[src.size:src.size + right_padding] = 0

    @staticmethod
    def pset_b32(dst, *, pattern):
        dst[:] = False
        dst[:1 if pattern == 'PAT_VL1' else 64] = True

    @staticmethod
    def pset_b16(dst, *, pattern):
        dst[:] = True

    @staticmethod
    def plt(dst, count, **kwargs):
        mask, remaining = dst
        mask[:] = np.arange(len(mask)) < count.value
        remaining.value = max(count.value - len(mask), 0)

    @staticmethod
    def vlds(dst, src, *, catalog_mode=None):
        data = src.reshape(-1)
        if catalog_mode == 'BRC_B32':
            dst[:] = data[0]
        else:
            n = min(len(dst), len(data), 64)
            dst[:n] = data[:n]

    @staticmethod
    def vsts(dst, src, mask, **kwargs):
        n = min(dst.size, len(mask))
        indices = np.flatnonzero(mask[:n])
        dst.flat[indices] = src[indices]

    @staticmethod
    def vshls(dst, src, *, shift, predicate, **kwargs):
        assert shift == 0
        dst[~predicate] = 0
        dst[predicate] = src[predicate]

    @staticmethod
    def vcvt_f16_to_f32(dst, src, mask):
        indices = np.flatnonzero(mask)
        dst[indices] = src[indices].astype(dst.dtype)

    vcvt_f32_to_f16 = vcvt_f16_to_f32
    vcvt_bf16_to_f32 = vcvt_f16_to_f32

    @staticmethod
    def vcvt_f32_to_bf16(dst, src, mask, **kwargs):
        values = src[mask].astype(np.float32)
        bits = values.view(np.uint32)
        rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        dst[:64][mask] = rounded.view(np.float32)

    @staticmethod
    def vdup(dst, value=None, mask=None, *, scalar=None, predicate=None):
        dst[predicate if predicate is not None else mask] = scalar if value is None else value.value

    @staticmethod
    def vmula(dst, acc, a, b, mask):
        dst[mask] = acc[mask] + a[mask] * b[mask]

    @staticmethod
    def vmaxs(dst, src, *, scalar, predicate):
        dst[predicate] = np.maximum(src[predicate], scalar)

    @staticmethod
    def vcmps_eq(dst, src, value=None, mask=None, *, scalar=None, predicate=None):
        p = predicate if predicate is not None else mask
        dst[:] = p & (src == (scalar if value is None else value.value))

    @staticmethod
    def vsel(dst, a, b, mask):
        dst[:] = np.where(mask, a, b)

    @staticmethod
    def vadd(dst, a, b, mask):
        dst[mask] = a[mask] + b[mask]

    @staticmethod
    def vmul(dst, a, b, mask):
        dst[mask] = a[mask] * b[mask]

    @staticmethod
    def vdiv(dst, a, b, mask):
        dst[mask] = a[mask] / b[mask]

    @staticmethod
    def vmuls(dst, src, *, scalar, predicate):
        dst[predicate] = src[predicate] * scalar

    @staticmethod
    def vadds(dst, src, *, scalar, predicate):
        dst[predicate] = src[predicate] + scalar

    @staticmethod
    def vsqrt(dst, src, mask):
        dst[mask] = np.sqrt(src[mask])

    @staticmethod
    def vexp(dst, src, mask):
        dst[mask] = np.exp(src[mask])

    @staticmethod
    def vcadd(dst, src, mask):
        dst[0] = src[mask].sum(dtype=np.float32)


@pytest.mark.parametrize('rows,row_factor,epsilon', [(2, 64, 1e-6), (3, 1, 0.125)])
def test_full_12288_reduction_both_outputs_and_row_batches(monkeypatch, rows, row_factor, epsilon):
    rt = VectorRuntime()
    params = dict(T=rt, ROW=rows, COL=12288, NUM_CORES=1,
                  BLOCK_FACTOR=rows, ROW_FACTOR=row_factor, EPSILON=epsilon)
    for k, v in params.items():
        monkeypatch.setattr(aligned, k, v)
    rng = np.random.default_rng(212)
    x1 = rng.normal(size=(rows, 12288)).astype(np.float16)
    x2 = rng.normal(size=x1.shape).astype(np.float16)
    # The second Former must contribute; a missing 4096-element tail is large.
    x2[:, 8192:] *= 3
    gamma = rng.uniform(0.5, 1.5, 12288).astype(np.float16)
    y, xout = np.zeros_like(x1), np.zeros_like(x1)
    rstd = np.zeros((rows, 1), dtype=np.float32)
    aligned.addrmsnorm_split_d_fp16_12288(x1, x2, gamma, y, rstd, xout)
    total = x1.astype(np.float32) + x2.astype(np.float32)
    expected_rstd = 1 / np.sqrt(np.mean(total * total, axis=1, keepdims=True) + epsilon)
    np.testing.assert_allclose(rstd, expected_rstd, rtol=2e-6)
    np.testing.assert_array_equal(xout, total.astype(np.float16))
    np.testing.assert_allclose(y, (total*expected_rstd*gamma).astype(np.float16), atol=0.004, rtol=0.001)
    batches = (rows+row_factor-1)//row_factor
    assert len(rt.stages) == 8*rows + 2*batches
    assert rt.stages.count('Former8192') == rows
    assert rt.stages.count('Former4096') == rows
    assert rt.stages.count('ComputeRstd') == batches
    assert rt.stages.count('ComputeLatterY') == 2*rows


@pytest.mark.parametrize('col,dtype,gamma_dtype,selected', [
    (12288, 'FP16', 'FP16', True), (12288, 'BF16', 'BF16', False),
    (12288, 'FP16', 'FP32', False), (8192, 'FP16', 'FP16', False),
    (32768, 'FP16', 'FP16', False), (33024, 'FP16', 'FP16', False),
])
def test_specialization_has_explicit_dtype_and_tiling_guard(col, dtype, gamma_dtype, selected):
    from pathlib import Path
    config = Path(__file__).resolve().parents[4]/'core/config/arc_config/950PR_9579/950PR_9579.yaml'
    op = EngAddRmsNormA5(OperatorInput(target=CustomHardwareTarget(config),
        input_dict=dict(row=1792, col=col, input_dtype=dtype, gamma_dtype=gamma_dtype, epsilon=0.125)))
    params = op._dynamic_shape_assign()
    assert (op.operator_dsl is aligned.addrmsnorm_split_d_fp16_12288) == selected
    assert params['EPSILON'] == 0.125


@pytest.mark.parametrize('col,rows,row_factor', [(8192, 3, 1), (4096, 4, 2), (32768, 2, 64), (33024, 2, 64)])
def test_compiled_other_add_layouts_numerically(monkeypatch, col, rows, row_factor):
    import importlib
    mod = importlib.import_module('ops.eng.add_rms_norm.a5.' + ('normal' if col <= 8192 else 'split_d'))
    fn = mod.addrmsnorm_normal_fp16 if col <= 8192 else mod.addrmsnorm_split_d_fp16_wide
    rt = VectorRuntime()
    for name, value in dict(T=rt, ROW=rows, COL=col, NUM_CORES=1, BLOCK_FACTOR=rows,
                            ROW_FACTOR=row_factor, EPSILON=0.125).items():
        monkeypatch.setattr(mod, name, value)
    rng = np.random.default_rng(217)
    a = rng.normal(size=(rows, col)).astype(np.float16)
    b = rng.normal(size=a.shape).astype(np.float16)
    b[:, -256:] *= 5
    g = rng.uniform(0.5, 1.5, col).astype(np.float16)
    y, xo, rs = np.zeros_like(a), np.zeros_like(a), np.zeros((rows, 1), np.float32)
    fn(a, b, g, y, rs, xo)
    total = a.astype(np.float32) + b.astype(np.float32)
    expected = 1 / np.sqrt(np.mean(total * total, axis=1, keepdims=True) + .125)
    np.testing.assert_allclose(rs, expected, rtol=2e-6)
    np.testing.assert_array_equal(xo, total.astype(np.float16))
    np.testing.assert_allclose(y, (total * expected * g).astype(np.float16), rtol=.001, atol=.004)


@pytest.mark.parametrize('col', [4096, 8192, 24576, 24640, 32768])
@pytest.mark.parametrize("rows", [3, 5])
def test_compiled_rms_layouts_numerically(monkeypatch, col, rows):
    import importlib
    mod = importlib.import_module('ops.eng.rms_norm.a5.' + ('normal' if col <= 8192 else 'split_d'))
    fn = mod.rmsnorm_normal_bf16_fp32_gamma if col <= 8192 else mod.rmsnorm_split_d_bf16_fp32_gamma
    target = CustomHardwareTarget(Path(__file__).resolve().parents[4] / "core/config/arc_config/950PR_9579/950PR_9579.yaml")
    op = EngRmsNormA5(OperatorInput(target=target, input_dict=dict(
        row=rows, col=col, input_dtype="BF16", gamma_dtype="FP32", epsilon=.125)))
    params = op._dynamic_shape_assign()
    params.update(T=VectorRuntime(), NUM_CORES=1, BLOCK_FACTOR=rows, ROW_FACTOR=2)
    if col <= 8192:
        params["UB_FACTOR"] = 2
    for name, value in params.items():
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, value)
    rng = np.random.default_rng(911)
    x = rng.normal(size=(rows, col)).astype(np.float32)
    x[:, -64:] *= 5
    x = (x.view(np.uint32) & 0xffff0000).view(np.float32)
    g = rng.uniform(.5, 1.5, col).astype(np.float32)
    y, rs = np.zeros_like(x), np.zeros((rows, 1), np.float32)
    fn(x, g, y, rs)
    expected = 1 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + .125)
    np.testing.assert_allclose(rs, expected, rtol=2e-6)
    np.testing.assert_allclose(y, x * expected * g, rtol=.004, atol=1e-6)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_swiglu_compiled_groups_tail_and_buffer_slot(monkeypatch, dtype):
    import ops.eng.swi_glu.a5.dsl as swiglu
    rt = VectorRuntime()
    params = dict(T=rt, ROW=1, COL=257, BASE_ROW_LEN=1, BASE_COL_LEN=256,
        ALIGNED_BASE_COL_LEN=256, ROW_TILE_NUM=1, COL_TILE_NUM=2,
        TOTAL_TILE_NUM=2, USED_CORE_NUM=1, BUFFER_NUM=2, ALIGN_ELEMENTS=16,
        dtype_x=dtype, dtype_y=dtype, VFSIM_OUT_DIR=None)
    for name, value in params.items():
        monkeypatch.setattr(swiglu, name, value)
    x = np.random.default_rng(76).normal(size=(1, 514)).astype(np.float32)
    if dtype == 'bfloat16':
        x = (x.view(np.uint32) & 0xffff0000).view(np.float32)
        y = np.zeros((1, 257), dtype=np.float32)
        swiglu.swi_glu_bf16(x, y)
    else:
        x = x.astype(np.float16)
        y = np.zeros((1, 257), dtype=np.float16)
        swiglu.swi_glu_fp16(x, y)
    a, b = np.split(x.astype(np.float32), 2, axis=-1)
    expected = a/(1+np.exp(-a))*b
    np.testing.assert_allclose(y, expected, rtol=.004 if dtype == 'bfloat16' else .001, atol=.001)
    assert len(rt.stages) == 8
    assert len(set(rt.stages)) == 4


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('col', [32, 96, 257, 4096, 8193])
def test_add_normal_native_fold_tail_and_row_batches(monkeypatch, dtype, col):
    import ops.eng.add_rms_norm.a5.normal as native
    from ops.eng.add_rms_norm.a5.tiling import _highest_power_of_two_le
    rt = VectorRuntime()
    kind = {'float32': 0, 'float16': 1, 'bfloat16': 2}[dtype]
    stride = ((col + (7 if kind == 0 else 15)) // (8 if kind == 0 else 16)) * (8 if kind == 0 else 16)
    params = dict(T=rt, ROW=3, COL=col, NUM_CORES=1, BLOCK_FACTOR=3,
                  ROW_FACTOR=2, EPSILON=.125, NUM_COL_ALIGN=stride,
                  FOLD_POINT=_highest_power_of_two_le(col), DTYPE_KIND=kind,
                  GAMMA_KIND=kind, dtype_x=dtype, dtype_gamma=dtype, dtype_rstd='float32')
    for name, value in params.items():
        monkeypatch.setattr(native, name, value)
    rng = np.random.default_rng(218)
    a = rng.normal(size=(3, col)).astype(np.float32)
    b = rng.normal(size=a.shape).astype(np.float32)
    b[:, -16:] *= 5
    g = rng.uniform(.5, 1.5, col).astype(np.float32)
    if kind == 1:
        a, b, g = (v.astype(np.float16) for v in (a, b, g))
    elif kind == 2:
        a, b, g = ((v.view(np.uint32) & 0xffff0000).view(np.float32) for v in (a, b, g))
    y, xo, rs = np.zeros_like(a), np.zeros_like(a), np.zeros((3, 1), np.float32)
    native.addrmsnorm_normal(a, b, g, y, rs, xo)
    total = a.astype(np.float32) + b.astype(np.float32)
    expected = 1 / np.sqrt(np.mean(total * total, axis=1, keepdims=True) + .125)
    np.testing.assert_allclose(rs, expected, rtol=2e-6)
    np.testing.assert_allclose(xo, total, rtol=.004 if kind == 2 else .001, atol=1e-5)
    np.testing.assert_allclose(y, total * expected * g, rtol=.004 if kind == 2 else .001, atol=1e-5)
    assert rt.stages == ['CalculateXAdd', 'SquareReduce_Rstd', 'CalculateY'] * 2


@pytest.mark.parametrize('dtype', ['FP32', 'FP16', 'BF16'])
@pytest.mark.parametrize('col', [12288, 20000, 32768, 33025])
def test_add_split_native_phase_work_and_numerics(monkeypatch, dtype, col):
    import ops.eng.add_rms_norm.a5.split_d as native
    from pathlib import Path
    target = CustomHardwareTarget(Path(__file__).resolve().parents[4] / 'core/config/arc_config/950PR_9579/950PR_9579.yaml')
    op = EngAddRmsNormA5(OperatorInput(target=target, input_dict=dict(row=3, col=col, input_dtype=dtype, epsilon=.125)))
    params = op._dynamic_shape_assign()
    rt = VectorRuntime()
    native_dtype = {'FP32': 'float32', 'FP16': 'float16', 'BF16': 'bfloat16'}[dtype]
    params.update(T=rt, NUM_CORES=1, BLOCK_FACTOR=3, ROW_FACTOR=2,
                  dtype_x=native_dtype, dtype_gamma=native_dtype, dtype_rstd='float32')
    for name, value in params.items():
        if hasattr(native, name):
            monkeypatch.setattr(native, name, value)
    rng = np.random.default_rng(219)
    a = rng.normal(size=(3, col)).astype(np.float32)
    b = rng.normal(size=a.shape).astype(np.float32)
    b[:, -128:] *= 5
    g = rng.uniform(.5, 1.5, col).astype(np.float32)
    if dtype == 'FP16':
        a, b, g = (v.astype(np.float16) for v in (a, b, g))
    elif dtype == 'BF16':
        a, b, g = ((v.view(np.uint32) & 0xffff0000).view(np.float32) for v in (a, b, g))
    y, xo, rs = np.zeros_like(a), np.zeros_like(a), np.zeros((3, 1), np.float32)
    native.addrmsnorm_split_d(a, b, g, y, rs, xo)
    total = a.astype(np.float32) + b.astype(np.float32)
    expected = 1 / np.sqrt(np.mean(total * total, axis=1, keepdims=True) + .125)
    np.testing.assert_allclose(rs, expected, rtol=2e-6)
    tol = .004 if dtype == 'BF16' else .001
    np.testing.assert_allclose(xo, total, rtol=tol, atol=1e-5)
    np.testing.assert_allclose(y, total * expected * g, rtol=tol, atol=1e-5)
    assert rt.stages.count('ComputeFormerImplV2') == 3 * params['FORMER_CALLS']
    assert rt.stages.count('ComputeRstd') == 2
    assert rt.stages.count('ComputeLatterY') == 3 * ((col + params['UB_FACTOR'] - 1) // params['UB_FACTOR'])


@pytest.mark.parametrize('dtype,gamma_dtype', [('FP32','FP32'), ('FP16','FP16'),
                                             ('FP16','FP32'), ('BF16','BF16'), ('BF16','FP32')])
@pytest.mark.parametrize('col', [32, 96, 257, 8193, 20000, 25000])
def test_rms_native_dtype_fold_and_split_tail(monkeypatch, dtype, gamma_dtype, col):
    import importlib
    from pathlib import Path
    from ops.eng.rms_norm.a5 import EngRmsNormA5
    target = CustomHardwareTarget(Path(__file__).resolve().parents[4] / 'core/config/arc_config/950PR_9579/950PR_9579.yaml')
    rows = 5
    op = EngRmsNormA5(OperatorInput(target=target, input_dict=dict(row=rows, col=col,
        input_dtype=dtype, gamma_dtype=gamma_dtype, epsilon=.125)))
    params = op._dynamic_shape_assign()
    split = op._tiling_result.mode == 'SPLIT_D'
    mod = importlib.import_module('ops.eng.rms_norm.a5.' + ('split_d' if split else 'normal'))
    rt = VectorRuntime()
    names = {'FP32':'float32', 'FP16':'float16', 'BF16':'bfloat16'}
    params.update(T=rt, NUM_CORES=1, BLOCK_FACTOR=rows, ROW_FACTOR=2,
                  dtype_x=names[dtype], dtype_y=names[dtype],
                  dtype_gamma=names[gamma_dtype], dtype_rstd='float32')
    if not split:
        params['UB_FACTOR'] = 2
    for name, value in params.items():
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, value)
    rng = np.random.default_rng(220)
    x = rng.normal(size=(rows, col)).astype(np.float32)
    x[:, -16:] *= 5
    g = rng.uniform(.5, 1.5, col).astype(np.float32)
    def convert(a, dtype):
        if dtype == 'FP16':
            return a.astype(np.float16)
        if dtype == 'BF16':
            return (a.view(np.uint32) & 0xffff0000).view(np.float32)
        return a
    x, g = convert(x, dtype), convert(g, gamma_dtype)
    y, rs = np.zeros_like(x), np.zeros((rows, 1), np.float32)
    (mod.rmsnorm_split_d if split else mod.rmsnorm_normal)(x, g, y, rs)
    expected = 1 / np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=1, keepdims=True) + .125)
    np.testing.assert_allclose(rs, expected, rtol=2e-6)
    np.testing.assert_allclose(y, x * expected * g, rtol=.004 if dtype == 'BF16' else .001, atol=1e-5)
