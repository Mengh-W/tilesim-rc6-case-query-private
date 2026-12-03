"""Cached FlexAttention HiVM: experimental additive-work repartition.

Run from the repository root:
  python -m examples.api.bottleneck_analysis.hivm_flex_attention.run_example
Add --predict to include the ordinary TileSim latency prediction (slower).
"""
import argparse
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
import time

import tilesim as ts
from core.backend.evaluation.request import EvaluationRequest, EvalInputs
from core.backend.planning.symbols import SymbolEnv
from core.common.backend_config import BackendConfig, resolve_backend
from core.pipeline.basic_operator import MirAnalysisInput
from core.pipeline.hivm.hivm_to_eng_sim import _full_grid_analysis_input
from core.performance_analysis.report import export_bottleneck_report
from ops.eng.adaptors.hivm.common.operator import EngHivm
from tilesim.bottleneck_analysis import BottleneckContext, analyze_bottlenecks


ROOT = Path(__file__).resolve().parent


def run_example(output_dir, *, predict=False):
    """Use the checked-in IR/control tensors; never modify source assets."""
    config=json.loads((ROOT/'request.json').read_text())
    metadata=json.loads((ROOT/'causal_tensor_data.json').read_text())
    source=ROOT/'flex.hivm.mlir'
    target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1,aic_core_num=20,aiv_core_num=40)
    request=config['bottleneck_analysis']
    start=time.monotonic()
    if predict:
        op_input=EngHivm.op_input_convert(dict(input_dict=config['input_dict'],target=target,
                                              extra_param={'hivm_path':str(source)}))
        op_input.param.tensor_data=metadata
        prediction=ts.predict_operator(EngHivm(op_input),bottleneck_analysis=request,
            source_path=str(source),bottleneck_output_dir=output_dir)
        summary=prediction.bottleneck_analysis
        latency=prediction.latency
    else:
        # The fast example intentionally bypasses ordinary prediction. This is
        # an in-repository analysis-only harness using the same HiVM preparation
        # and analyzer as predict_operator; no new public API is implied.
        backend=resolve_backend(BackendConfig(target=target))
        symbols=SymbolEnv({'hivm_data_'+key.lstrip('%'):value for key,value in metadata.items()})
        param=SimpleNamespace(input_dict=config['input_dict'],tensor_data=metadata)
        item=MirAnalysisInput(None,backend,symbols,EvaluationRequest(backend=backend,inputs=EvalInputs(symbols=symbols)))
        item.load_balance_factory=partial(_full_grid_analysis_input,source.read_text(),param,item)
        report=analyze_bottlenecks(BottleneckContext(None,'hivm_ir',source_path=str(source),mir_inputs=[item]),request)
        summary=export_bottleneck_report(report,output_dir)
        latency=None
    result=dict(bottleneck_analysis=summary,elapsed_seconds=time.monotonic()-start,
                original_prediction_latency_us=latency)
    Path(output_dir).mkdir(parents=True,exist_ok=True)
    (Path(output_dir)/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/hivm_flex_attention'))
    parser.add_argument('--predict',action='store_true')
    args=parser.parse_args()
    print(json.dumps(run_example(args.output_dir,predict=args.predict),indent=2))


if __name__=='__main__':
    main()
