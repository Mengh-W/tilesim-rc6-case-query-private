from core.backend.engineering_costmodel.op_model.moe_gating_topk import MoeGatingTopK
from core.common.entity import DType, VecOpType


def _e_k_model(rows):
    return MoeGatingTopK(
        DType.BF16,
        DType.BF16,
        [[rows, 8], [rows, 8], [rows, 256]],
        input_shape=[[rows, 256], [256]],
        k=8,
        k_group=4,
        group_count=8,
        group_select_mode=1,
        renorm=0,
        norm_type=1,
        out_flag=False,
    )


def test_e_k_fullload_dispatch_matches_910b_host_predicate():
    model = _e_k_model(57360)

    assert model.kernel_path == "e_k_fullload"
    op_types = [op.op_type for op in model._op]
    assert op_types.count(VecOpType.VBS32) == 20
    assert op_types.count(VecOpType.VREDUCEV2) == 20
    assert op_types.count(VecOpType.VMS4V2) == 1


def test_e_k_fullload_operation_structure_does_not_depend_on_row_shape():
    small = _e_k_model(1)
    large = _e_k_model(57360)

    assert [op.op_type for op in small._op] == [op.op_type for op in large._op]


def test_e_k_fullload_requires_bias_and_sum_group_selection():
    no_bias = MoeGatingTopK(
        DType.BF16,
        DType.BF16,
        [[57360, 8], [57360, 8], [57360, 256]],
        input_shape=[[57360, 256], []],
        k=8,
        k_group=4,
        group_count=8,
        group_select_mode=1,
        renorm=0,
        norm_type=1,
    )
    max_group = MoeGatingTopK(
        DType.BF16,
        DType.BF16,
        [[57360, 8], [57360, 8], [57360, 256]],
        input_shape=[[57360, 256], [256]],
        k=8,
        k_group=4,
        group_count=8,
        group_select_mode=0,
        renorm=0,
        norm_type=1,
    )

    assert no_bias.kernel_path == "generalized"
    assert max_group.kernel_path == "generalized"


def test_accurate_softmax_without_group_path_is_preserved():
    model = MoeGatingTopK(
        DType.BF16,
        DType.BF16,
        [[58704, 8], [58704, 8], [58704, 128]],
        input_shape=[[58704, 128], []],
        k=8,
        k_group=1,
        group_count=1,
        group_select_mode=1,
        renorm=0,
        norm_type=0,
    )

    assert model.kernel_path == "without_group"
    assert model._op[0].op_type == VecOpType.CONV_BF162F32
