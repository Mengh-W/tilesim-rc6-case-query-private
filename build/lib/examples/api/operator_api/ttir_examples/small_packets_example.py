"""Run from the project root: python -m examples.api.operator_api.ttir_examples.small_packets_example."""
import argparse
import json
from pathlib import Path

from api.operator_api.op_latency_predict import op_latency_predict, save_optimization_hints_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="small_packets_output")
    args = parser.parse_args()
    folder = Path(args.output_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "ttir_code" / "small_packets.ttir"
    result = op_latency_predict({
        "op_name": "TTIR", "input_dict": {}, "backend_type": "eng",
        "target": {"type": "builtin", "arch": "910B1", "aiv_core_num": 1},
        "extra_param": {"ttir_path": str(source),
                        "output": {"output_dir": str(folder), "retain_trace": False,
                                   "collect_small_packets": True}},
    })
    (folder / "prediction.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    save_optimization_hints_csv(result["optimization_hints"], str(folder / "optimization_hints.csv"))
    print(f"Reports and annotated original IR: {folder}")


if __name__ == "__main__":
    main()
