"""Causal attention-score workload: later query tiles process more key tiles.

This models the triangular QK GEMM phase, not a complete FlashAttention kernel.
No softmax/online reduction is split or reordered by the suggested placement.
Run from the repository: python examples/api/bottleneck_analysis/causal_attention.py
"""
import json

import tilesim as ts


@ts.T.prim_func
def causal_scores(Q: ts.T.Tensor((8, 16, 16), 'float16'),
                  K: ts.T.Tensor((8, 16, 16), 'float16'),
                  S: ts.T.Tensor((8, 8, 16, 16), 'float32')):
    with ts.T.task('query_row', grid=(8,), core_type='AIC') as row:
        q_l1 = ts.T.alloc.l1((16, 16), 'float16')
        k_l1 = ts.T.alloc.l1((16, 16), 'float16')
        q_l0 = ts.T.alloc.l0a((16, 16), 'float16')
        k_l0 = ts.T.alloc.l0b((16, 16), 'float16')
        score = ts.T.alloc.l0c((16, 16), 'float32')
        ts.T.copy(Q[row, 0:16, 0:16], q_l1)
        ts.T.copy(q_l1, q_l0)
        for col in ts.T.serial(row + 1):
            ts.T.copy(K[col, 0:16, 0:16], k_l1)
            ts.T.copy(k_l1, k_l0)
            ts.T.compute.gemm(q_l0, k_l0, score, init=True, transpose_b=True)
            ts.T.copy(score, S[row, col, 0:16, 0:16])


def run_example():
    return ts.simulate_operator(
        causal_scores,
        target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=4, aiv_core_num=8),
        core_mapping=ts.by_index(lambda row: row // 2, name='contiguous_query_rows'),
        bottleneck_analysis={'bottleneck_types': ['load_balance'], 'options': {}},
    )


if __name__ == '__main__':
    print(json.dumps(run_example().bottleneck_analysis, indent=2))
