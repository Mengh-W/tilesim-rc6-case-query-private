"""Small-packet analysis using the same public report contract as causal_attention.

Run from the repository:
  python -m examples.api.bottleneck_analysis.small_packets
  python -m examples.api.bottleneck_analysis.small_packets --output-dir small_packets_analysis
"""
import argparse
import json
from pathlib import Path

import tilesim as ts
from ops.eng.adaptors.ttir.common.operator import EngTriton
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam


def run_example(output_dir=None):
    source = Path(__file__).resolve().parents[1] / "operator_api/ttir_examples/ttir_code/small_packets.ttir"
    inputs = ts.OperatorInput(
        target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=1, aiv_core_num=1),
        input_dict={}, param=TTIRExtraParam(ttir_path=str(source)),
    )
    return ts.predict_operator(
        EngTriton, inputs,
        bottleneck_analysis={"bottleneck_types": ["small_packets"], "options": {}},
        bottleneck_output_dir=output_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_example(args.output_dir).bottleneck_analysis, ensure_ascii=False, indent=2))
