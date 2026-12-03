"""Source-independent integer affine normalization."""
import ast


def fold_affine_expr(expr, *, bounds=None):
    """Reduce integer affine expressions, including exact byte/unit division."""
    def linear(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return {None: node.value}
        if isinstance(node, ast.Name):
            return {node.id: 1}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return {k:-v for k,v in linear(node.operand).items()}
        if not isinstance(node, ast.BinOp): raise ValueError('non-affine')
        a,b = linear(node.left),linear(node.right)
        if isinstance(node.op, (ast.Add,ast.Sub)):
            result=dict(a); sign=-1 if isinstance(node.op,ast.Sub) else 1
            for k,v in b.items():result[k]=result.get(k,0)+sign*v
            return {k:v for k,v in result.items() if v}
        if isinstance(node.op,ast.Mult):
            if set(a)-{None}: a,b=b,a
            if set(a)-{None}: raise ValueError('non-affine product')
            return {k:v*a.get(None,0) for k,v in b.items()}
        if isinstance(node.op,ast.FloorDiv) and not set(b)-{None}:
            divisor=b.get(None,0)
            if divisor and all(v%divisor==0 for v in a.values()):
                return {k:v//divisor for k,v in a.items()}
        if isinstance(node.op, ast.Mod) and not set(b)-{None}:
            divisor = b.get(None, 0)
            lo = hi = a.get(None, 0)
            for name, coefficient in a.items():
                if name is None:
                    continue
                if bounds is None or name not in bounds:
                    raise ValueError('unbounded modulo')
                low, high = bounds[name]
                lo += coefficient * (low if coefficient >= 0 else high)
                hi += coefficient * (high if coefficient >= 0 else low)
            if divisor > 0 and lo // divisor == hi // divisor:
                result = dict(a)
                result[None] = result.get(None, 0) - (lo // divisor) * divisor
                return {k: v for k, v in result.items() if v}
        raise ValueError('non-affine division')
    try:
        terms=linear(ast.parse(str(expr), mode='eval').body)
        if not set(terms)-{None}: return terms.get(None,0)
        return ' + '.join(str(v) if k is None else (k if v==1 else f'({v}) * {k}')
                          for k,v in sorted(terms.items(),key=lambda x:x[0] or '') if v) or 0
    except (ValueError, SyntaxError, TypeError):
        return str(expr)
