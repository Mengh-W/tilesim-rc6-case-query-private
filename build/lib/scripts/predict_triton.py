"""Predict one ordinary TTIR through TileSim, without collector dependencies."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ttir', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--entry')
    parser.add_argument('--bind', action='append', default=[])
    parser.add_argument('--grid', help='Launch dimensions, e.g. 8 or 4,2')
    parser.add_argument('--tensor-inputs', type=Path, help='JSON pointer-argument to concrete index/control data mapping')
    parser.add_argument('--target', help='Hardware target (default: target recorded in the dataset)')
    parser.add_argument('--output', type=Path, help='Save the full result, including events, to this JSON file')
    args = parser.parse_args()
    from tilesim import predict_ttir
    try:
        bindings = dict((name, json.loads(value)) for name,value in (s.split('=',1) for s in args.bind))
        result = predict_ttir(args.ttir, data_dir=args.data,
            entry=args.entry, bindings=bindings, target=args.target,
            grid=[int(x) for x in args.grid.split(',')] if args.grid else None,
            tensor_inputs=json.loads(args.tensor_inputs.read_text(encoding='utf-8')) if args.tensor_inputs else None)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        summary = {key: result[key] for key in ('status', 'predicted_us', 'reason') if key in result}
        if result.get('missing'):
            summary['missing_tileop'] = next(iter(result['missing'].values()))['op']
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if result['predicted_us'] is not None else 2
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps(dict(error=str(exc)), ensure_ascii=False))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
