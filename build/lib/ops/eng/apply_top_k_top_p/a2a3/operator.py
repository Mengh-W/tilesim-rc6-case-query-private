# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""ApplyTopKTopPCustom 工程可达(ENG)建模。

算子 (Ascend910_9362/910B3, 40 vector cores) 存在「快慢 shape」缺陷：
  - 慢路径 ~280ms (k=V, 平坦分布 -> ~90% 词表成为 survivor)
  - 快路径 ~12.7ms (k=50, survivors<=50)
msprof 根因：慢路径逐 survivor 4B 随机 GM 散写 + S<->MTE3 屏障 (aiv_mte3=62%, scalar=29%)，
无法跨核并行；而 softmax/cumsum/mask 等「全词表固定阶段」正常跨 40 核并行。

本模型复现该机理：
  - 固定阶段 (softmax->cumsum->nucleus+topk mask->-inf 填充): task grid=(B,) 跨核并行,
    贡献 ~12.7ms (快路径主导、慢路径次要)。
  - 散写 survivors: 专用 ts.scatter 原语, task grid=(1,) 串行, 按 rows*survivors*per_survivor
    一次性计费 (4B 小包 pkt_param + 标量开销), 贡献慢路径 ~267ms。
survivors 是数据相关延迟代理 (延迟 ∝ survivors)；固定阶段与散写均写回输出 y -> WAW 串行,
总延迟 = 固定 + 散写, 标定到慢 ~280ms / 快 ~12.7ms。
"""
import math
from typing import Any

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.apply_top_k_top_p.a2a3.dsl import apply_top_k_top_p_l0

@op_registry.register(OpType.ApplyTopKTopPCustom, BackendType.ENG)
class EngApplyTopKTopPCustom(EngineeringOperator):
    """ApplyTopKTopPCustom 算子的工程表示（复现快慢 shape 缺陷机理）"""

    operator_dsl = apply_top_k_top_p_l0

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"batch", "vocab", "survivors", "input_dtype", "output_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngApplyTopKTopPCustom.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        # shapes 分支：survivors 数据相关，shapes 无法表达 -> 要求 input_dict
        raise ValueError(
            f"[EngOp.{EngApplyTopKTopPCustom.op_name}]: ApplyTopKTopPCustom 需通过 input_dict "
            "提供 survivors（数据相关延迟代理），请改用 input_dict 模式"
        )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        batch = int(input_dict["batch"])
        vocab = int(input_dict["vocab"])
        survivors = int(input_dict["survivors"])
        dtype_x_val = DType.from_str(input_dict["input_dtype"])
        dtype_y_val = DType.from_str(input_dict["output_dtype"])

        # V 巨大 -> tile_m = 1 -> lane_rows = ceildiv(1, 2) = 1 行/块（最大跨核并行）
        tile_m = max(1, 8000 // vocab)

        return {
            "B": batch,
            "V": vocab,
            "SURVIVORS": survivors,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


def _run_case(name: str, batch: int, vocab: int, survivors: int, aiv_core_num: int = 40):
    op_input = {
        "input_dict": {
            "batch": batch,
            "vocab": vocab,
            "survivors": survivors,
            "input_dtype": DType.FP32.name,
            "output_dtype": DType.FP32.name,
        },
        "target": BuiltinHardwareTarget(
            ArchName.N910B1, aiv_core_num=aiv_core_num
        ),
    }
    op_input_obj = EngApplyTopKTopPCustom.op_input_convert(op_input)
    res = EngApplyTopKTopPCustom(op_input_obj).run()
    latency_ms = res.latency / 1e3
    print(f"\n===== {name}: B={batch} V={vocab} survivors={survivors} =====")
    print(f"latency: {res.latency:.1f} us  ({latency_ms:.2f} ms)")
    print(
        f"--aiv_vec_time: {res.aiv_vec_time:.1f}\n"
        f"--aiv_mte3_time: {res.aiv_mte3_time:.1f}  (散写小包存储主导)\n"
        f"--aiv_mte2_time: {res.aiv_mte2_time:.1f}"
    )
    return res


if __name__ == "__main__":
    # 慢路径 (k=V=151936, p=0.9, 平坦分布 -> 90% 词表成为 survivor)  实测 ~280ms
    _run_case("SLOW  (k=V,  p=0.9)", 384, 151936, 136605)
    # 快路径 (k=50,     p=0.9 -> survivors<=50)                       实测 ~12.7ms
    _run_case("FAST  (k=50, p=0.9)", 384, 151936, 45)
