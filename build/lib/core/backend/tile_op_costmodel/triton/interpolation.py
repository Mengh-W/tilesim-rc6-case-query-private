"""Exact-first costs, then bounded linear interpolation of compatible shapes.

Strict geometry interpolation is preferred. Audited dense-pointwise cost
families additionally normalize representation details and ordinary FP32
add/multiply literals. Dtypes, execution-changing semantics and measurement
contracts stay isolated. Shape endpoints share a directory and barrier mode.
"""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import math
import re
from statistics import median

import numpy as np
from scipy.optimize import linprog

from .calibration import load_data
from .contracts import digest


POINTWISE = {
    'add', 'sub', 'mul', 'div', 'add_scalar', 'sub_scalar', 'mul_scalar', 'div_scalar',
    'abs', 'exp', 'log', 'sqrt', 'rsqrt', 'floor', 'sin', 'cos', 'tanh', 'sigmoid',
    'min', 'max', 'cast', 'compare', 'select', 'clamp',
    'bitwise_and', 'bitwise_or', 'bitwise_not', 'fill',
}
POLICIES = {'compiler-required-prefix-padding-copies', 'explicit-mir-events'}


class MissingShapeCalibration(ValueError):
    """No qualified exact cost or enclosing compatible shape samples."""


def is_unit_axis_view(spec):
    """tt.expand_dims inserts one unit axis without moving or duplicating data."""
    signature=spec.get('signature',{})
    if (spec.get('version')!=3 or spec.get('op')!='broadcast'
            or signature.get('operation')!='tt.expand_dims'
            or len(spec.get('inputs',[]))!=1 or spec.get('transforms')):
        return False
    source,output=spec['inputs'][0],spec['output']
    axis=signature.get('attributes',{}).get('axis')
    if type(axis) is not int:return False
    for name in ('dtype','storage','mask'):
        if source.get(name)!=output.get(name):return False
    for name in ('shape','block_shape'):
        dims=source.get(name)
        if dims is None or not 0<=axis<=len(dims):return False
        if output.get(name)!=dims[:axis]+[1]+dims[axis:]:return False
    return True


def shape_descriptor(spec):
    """Return semantic family and full logical/physical geometry coordinates.

    Keeping rank and unit axes avoids conflating rows, broadcasts and reductions.
    Tensor type dimensions are geometry too, not a second exact-shape constraint.
    """
    geometry = []

    def dims(values):
        geometry.extend(values)
        return ['unit' if n == 1 else 'dim' for n in values]

    def type_string(value):
        def replace(match):
            values = [int(v) for v in match.group(1).rstrip('x').split('x')]
            return 'tensor<' + 'x'.join(dims(values)) + 'x'
        return re.sub(r'tensor<((?:\d+x)+)', replace, value)

    def semantic(value, key=None):
        if isinstance(value, dict):
            return {k: semantic(v, k) for k, v in sorted(value.items())}
        if isinstance(value, list):
            if key in ('shape', 'block_shape', 'input_shape', 'output_shape', 'sizes') and all(type(n) is int for n in value):
                return dims(value)
            return [semantic(v) for v in value]
        if isinstance(value, str):
            return type_string(value)
        return value

    def operand(value):
        value = deepcopy(value)
        if 'elements' in value:
            # Legacy packets already normalize singleton dimensions.
            n, block = value.pop('elements'), value.pop('block')
            value['geometry'] = dims([n, block])
            value['mask_kind'] = 'prefix' if n < block else 'full'
        elif value.get('mask'):
            mask = value['mask']
            for name in ('elements', 'block'):
                if name in mask:
                    geometry.append(mask[name])
                    mask[name] = 'dim'
        return semantic(value)

    family = {k: deepcopy(v) for k, v in spec.items() if k not in ('key', 'inputs', 'output')}
    if spec['op'] == 'range' and 'signature' in family:
        # A make_range endpoint is shape, while its start/step remain semantics.
        attrs = family['signature'].get('attributes', {})
        if type(attrs.get('end')) is int:
            geometry.append(attrs['end'])
            attrs['end'] = 'shape_endpoint'
    family = semantic(family)
    family['inputs'] = [operand(v) for v in spec['inputs']]
    family['output'] = operand(spec['output'])
    return digest(family), tuple(geometry)


def _operand(value):
    if value.get('storage', 'UB') != 'UB' or value.get('layout', 'ND') != 'ND':
        return None
    if 'shape' in value:
        shape, block = value['shape'], value['block_shape']
        if len(shape) != len(block) or any(n > b for n,b in zip(shape,block)):
            return None
        n, b = math.prod(shape), math.prod(block)
    else:
        n, b = value['elements'], value['block']
    if n < 1 or b < n:
        return None
    mask = value.get('mask')
    if mask and (mask.get('kind') != 'prefix' or mask.get('elements') != n or mask.get('block') != b):
        return None
    # Unknown layout/packing fields cannot silently disappear from the family.
    if set(value)-{'shape','block_shape','elements','block','dtype','storage','storage_dtype','layout','mask'}:
        return None
    return n, b, value['dtype'], value.get('storage_dtype', 'int8' if value['dtype']=='bool' else value['dtype'])


def _operation(op, dtypes):
    floating = dtypes[0].startswith(('float', 'bfloat'))
    suffix = 'f' if floating else 'i'
    if op in ('add','sub','mul','div','add_scalar','sub_scalar','mul_scalar','div_scalar'):
        return 'arith.' + op.removesuffix('_scalar') + suffix
    return {'abs':'math.absf', 'min':'arith.minnumf', 'max':'arith.maxnumf', 'compare':'arith.cmp'+suffix,
            'select':'arith.select', 'clamp':'tt.clampf', 'bitwise_and':'arith.andi',
            'bitwise_or':'arith.ori', 'bitwise_not':'arith.xori'}.get(op, 'math.'+op)


def _cast_operation(src, dst):
    # Match only the legacy numeric conversions whose source semantics are known.
    if src == 'float32' and dst in ('float16','bfloat16'): return 'arith.truncf'
    if src in ('float16','bfloat16') and dst == 'float32': return 'arith.extf'
    if src == 'int32' and dst == 'float32': return 'arith.sitofp'
    if src == 'float32' and dst == 'int32': return 'arith.fptosi'
    return None


def _scalar_class(op, dtype, value):
    # Local lowered IR shows vadds for epsilon literals and vmuls for 2, 4, 25.
    # Do not extend that observation to integer strength reduction, division,
    # neutral/annihilator constants, NaN/Inf, or subnormal/overflowing literals.
    if dtype != 'float32' or op not in ('add_scalar','mul_scalar'):
        return value
    if type(value) not in (int,float) or not math.isfinite(value): return value
    if not 1.1754943508222875e-38 <= abs(value) <= 3.4028234663852886e38: return value
    if op == 'mul_scalar' and value in (-1,1): return value
    return 'ordinary_fp32_literal'


def cost_descriptor(spec):
    """Return (family, physical work, normalization rules), or no relaxation.

    Prefix initialization and GM transfers are outside the retained compute
    window. Dense elementwise math traverses BLOCK, including padded lanes.
    Unit dimensions are views. True row geometry and scalar one-point lowering
    remain separate: their vector loads/stores and loop structure can differ.
    """
    op = spec['op']
    if (op not in POINTWISE or spec.get('boundary') != 'retained_vf'
            or spec.get('backend') != 'triton_simd' or spec.get('auxiliary_policy') not in POLICIES):
        return None
    operands = [_operand(v) for v in [*spec['inputs'], spec['output']]]
    if not operands or any(v is None for v in operands): return None
    n, block = operands[-1][:2]
    if any(v[:2] != (n,block) for v in operands): return None
    arity = 0 if op=='fill' else 3 if op=='select' else 2 if op in {'add','sub','mul','div','min','max','compare','bitwise_and','bitwise_or'} else 1
    if len(spec['inputs']) != arity: return None
    def work_shape(value):
        return [d for d in value.get('block_shape', [value.get('block',1)]) if d != 1] or [1]
    geometry = work_shape(spec['output'])
    if any(work_shape(value)!=geometry for value in spec['inputs']): return None
    # Expand/reshape by unit dimensions is a view. Real broadcast/materialization
    # has different memory access and must continue using the strict family.
    for item in spec.get('transforms', []):
        for transform in item['transforms']:
            if transform['operation'] not in ('tt.expand_dims','tt.reshape'):
                return None
            if ([d for d in transform.get('shape', []) if d != 1] or [1]) != geometry: return None
    attrs = dict(spec.get('attrs', {}))
    signature = spec.get('signature')
    sigattrs = dict(signature.get('attributes', {})) if signature else {}
    dtypes = [v[2] for v in operands]
    operation = signature['operation'] if signature else _operation(op, dtypes)
    rules = ['packet_format', 'contiguous_unit_axes', 'load_store_prefix_mask', 'physical_block_work']
    if op=='fill':
        if set(attrs)!={'value'} or spec.get('transforms'): return None
        if operation not in ('arith.constant','tt.store'): return None
        if sigattrs.pop('constant',attrs['value']) != attrs['value']: return None
        operation='materialized_ub_fill'
        rules.append('fill_consumer_provenance')
    elif op.endswith('_scalar'):
        expected = {'value','side'} if op in ('sub_scalar','div_scalar') else {'value'}
        if set(attrs) != expected: return None
        value = _scalar_class(op, dtypes[0], attrs['value'])
        if value != attrs['value']:
            attrs['value'] = value
            rules.append('ordinary_fp32_scalar_literal')
    elif op == 'compare':
        predicate = attrs.get('predicate')
        if predicate is None and set(attrs)=={'arithmetic_flags'}:
            match = re.fullmatch(r'predicate=(\w+)', attrs['arithmetic_flags'])
            if match: predicate = match[1]
        if predicate is None or set(attrs)-{'predicate','arithmetic_flags'}: return None
        if sigattrs.get('predicate', predicate) != predicate: return None
        attrs = {'predicate': predicate}
        sigattrs.pop('predicate',None)
    elif op == 'cast':
        inferred = _cast_operation(dtypes[0], dtypes[-1])
        if signature is None:
            if inferred is None: return None
            operation = inferred
        if set(attrs)-{'rounding'}: return None
        raw = attrs.get('rounding', 'CAST_NONE')
        # Older source annotations accidentally retained the textual type suffix.
        # Strip only an explicitly recognized rounding token followed by a colon.
        match = re.fullmatch(r'(rtne|rtz)(?:\s*:.*)?', raw)
        rounding = match[1] if match else raw
        if rounding == 'CAST_NONE' and operation in ('arith.truncf','arith.sitofp','arith.fptosi'):
            rounding = 'rtz' if operation=='arith.fptosi' else 'rtne'
        if 'rounding' in sigattrs:
            other = re.fullmatch(r'(rtne|rtz)(?:\s*:.*)?', sigattrs.pop('rounding'))
            if other is None or other[1] != rounding: return None
        # Widening and integer truncation have no floating rounding choice.
        if operation in ('arith.extf','arith.extsi','arith.extui','arith.trunci','arith.bitcast','tt.bitcast'):
            if rounding not in ('rtne','rtz','CAST_NONE'): return None
            rounding = 'not_applicable'
        attrs = {'rounding': rounding}
        rules.append('cast_annotation_spelling')
    elif op == 'clamp':
        if set(attrs) != {'lower','upper','propagate_nan'}: return None
        if sigattrs.get('propagate_nan',attrs['propagate_nan']) != attrs['propagate_nan']: return None
        sigattrs.pop('propagate_nan',None)
    elif attrs:
        return None
    if sigattrs: return None  # Never discard arithmetic/fast-math/overflow flags.
    # Signature operation is retained: signedness, NaN variants and conversion
    # kinds cannot cross families even when dtype names happen to agree.
    family = dict(policy='dense_pointwise_v1',op=op,operation=operation,attrs=attrs,
        operands=[v[2:] for v in operands], input_aliases=spec['input_aliases'],
        boundary=spec['boundary'],backend=spec['backend'], physical_rank=len(geometry),
        one_point=block==1)
    return digest(family), tuple(geometry), rules


def linear_weights(points, target):
    """Local barycentric interpolation; reject any extrapolation.

    The LP minimizes squared distance to the query subject to nonnegative
    barycentric weights reproducing every geometry coordinate. In one dimension
    this selects the adjacent bracketing samples; in multiple dimensions it
    selects a local enclosing simplex. Correlated dimensions need no special
    casing. A bounding box alone is deliberately insufficient.
    """
    points = np.asarray(points, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(points) == 0:
        return None
    same = np.flatnonzero(np.all(points == target, axis=1))
    if len(same):
        weights = np.zeros(len(points)); weights[same[0]] = 1.
        return weights
    if len(points) < 2 or points.shape[1] == 0:
        return None
    low, high = points.min(axis=0), points.max(axis=0)
    if np.any(target < low) or np.any(target > high):
        return None
    varying = high > low
    offsets = ((points - target)[:, varying] / (high - low)[varying])
    result = linprog(np.sum(offsets**2, axis=1),
                     A_eq=np.vstack([np.ones(len(points)), offsets.T]),
                     b_eq=np.r_[1., np.zeros(offsets.shape[1])],
                     bounds=(0, None), method='highs')
    if not result.success:
        return None
    weights = np.maximum(result.x, 0)
    weights /= weights.sum()
    if not np.allclose(weights @ offsets, 0, atol=1e-9, rtol=0):
        return None
    return weights


def provenance(model, key, *, fit_details=False):
    profile = model['profiles'][key]
    source = dict(packet_key=key, dataset=model['dataset'], csv_sha256=model['csv_sha256'],
        run=model['run'], barrier=model['barrier'], completion_us=profile['completion_us'],
        train_case_ids=profile['train_case_ids'],
        training_sample_ids={str(cid): model['sample_ids_by_case'].get(cid, []) for cid in profile['train_case_ids']})
    if fit_details:
        source.update(formula='C = fitted_first_window_A - anchor_boundary_B',
            first_window_us=profile['first_window_us'], boundary_removed_us=model['boundary_us'],
            occupancy_us=profile['occupancy_us'], probe_loop_us=profile['loop_us'],
            fit_mode=profile.get('fit_mode','reservation_completion'), repeat_step_us=profile.get('repeat_step_us'),
            quality=model['quality']['profiles'][key], compiler_session=model['session'], physical_core=model['physical_core'])
    return source


class ShapeResolver:
    def __init__(self, *models):
        self.contract = models[0]['contract']
        self.context = dict(csv_sha256=models[0]['csv_sha256'], barrier=models[0]['barrier'])
        self.cache = {}
        self.sources = defaultdict(list)
        self.groups = defaultdict(list)
        self.compatible_groups = defaultdict(list)
        for model in models:
            for key, profile in model['profiles'].items():
                if (model['quality']['profiles'][key]['accepted']
                        and math.isfinite(profile['completion_us']) and profile['completion_us'] > 0):
                    self.sources[key].append(model)
        for key, sources in sorted(self.sources.items()):
            spec = sources[0]['profiles'][key]['contract']
            if any(source['profiles'][key]['contract'] != spec for source in sources[1:]):
                raise ValueError(f'Conflicting calibration contracts for packet {key}')
            family, geometry = shape_descriptor(spec)
            self.groups[family].append((key, geometry))
            compatible = cost_descriptor(spec)
            if compatible:
                family, geometry, _ = compatible
                self.compatible_groups[family].append((key, geometry))

    def _measurement(self, key, *, fit_details=False):
        sources = [provenance(source, key, fit_details=fit_details) for source in self.sources[key]]
        if len(sources) == 1:
            return sources[0]
        return dict(packet_key=key, **self.context, completion_us=median(s['completion_us'] for s in sources),
                    formula='median(qualified_completion_us)', calibration_sources=sources)

    def _endpoints(self, groups, family, target, *, average_duplicates=False):
        candidates = groups.get(family, ())
        if not candidates:
            return [], 0
        points = [geometry for _, geometry in candidates]
        weights = linear_weights(points, target)
        if weights is None:
            return [], len(candidates)
        if average_duplicates:
            # Compatible pointwise contracts can share the same work at a point.
            for point in set(points):
                ids = [i for i, p in enumerate(points) if p == point]
                weights[ids] = float(weights[ids].sum()) / len(ids)
        used = [(candidate, float(w)) for candidate, w in zip(candidates, weights) if w > 0]
        return used, len(candidates)

    def resolve(self, spec):
        key = spec['key']
        if is_unit_axis_view(spec):
            # Keep the MIR node and its dependency edges. This is a structural
            # zero-cost view, not missing-calibration fallback or a measurement.
            return 0.,dict(match_kind='structural_view',packet_key=key,completion_us=0.,
                calibrated=False,source_operation='tt.expand_dims',
                reason='unit_axis_view_no_independent_compute',dependencies_preserved=True)
        if key in self.cache:
            result = self.cache[key]
            if isinstance(result, str): raise MissingShapeCalibration(result)
            return result
        if key in self.sources:
            metadata = dict(match_kind='exact', **self._measurement(key, fit_details=True))
            result = (metadata['completion_us'], metadata)
            self.cache[key] = result
            return result
        family, target = shape_descriptor(spec)
        compatibility_policy, rules = 'strict_shape', []
        used, count = self._endpoints(self.groups, family, target)
        compatible = cost_descriptor(spec)
        if not used and compatible:
            family, target, rules = compatible
            compatibility_policy = 'dense_pointwise_v1'
            used, compatible_count = self._endpoints(self.compatible_groups, family, target, average_duplicates=True)
            count += compatible_count
        if used:
            endpoints = [dict(**self._measurement(k), weight=w, geometry=list(g)) for (k,g),w in used]
            value = sum(e['weight'] * e['completion_us'] for e in endpoints)
            metadata = dict(match_kind='shape_interpolation', **self.context,
                formula='C(shape) = sum(nonnegative barycentric_weight * qualified_endpoint_completion)',
                shape_geometry=list(target), interpolation_sources=endpoints,
                interpolation_method='local_linear_convex_hull', extrapolated=False,
                compatibility_policy=compatibility_policy, compatibility_rules=rules,
                same_geometry_reuse=all(tuple(c[1])==tuple(target) for c,_ in used),
                exact_unavailable_reason='Missing or quality-rejected exact profile',
                quality=dict(accepted=True, basis='qualified_endpoints; query contract not directly qualified'))
            result = (value, metadata)
            self.cache[key] = result
            return result
        reason = 'no_compatible_shape_samples' if not count else 'shape_outside_sample_hull'
        self.cache[key] = reason
        raise MissingShapeCalibration(reason)


@lru_cache(maxsize=8, typed=True)
def _cached_resolver(data, barrier):
    return ShapeResolver(*data.models(barrier=barrier))


def resolver_for(data_dir, barrier=False):
    """Reuse the resolver until the raw files in this directory change."""
    return _cached_resolver(load_data(data_dir), barrier)
