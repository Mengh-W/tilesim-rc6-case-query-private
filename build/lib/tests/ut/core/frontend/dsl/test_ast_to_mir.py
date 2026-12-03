import pytest

from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.frontend.ir.mir.channel import ChannelMode
from core.frontend.ir.mir.core import IfOp, MirOp, TaskOp
from core.frontend.ir.mir.effects import EffectKind
from core.frontend.ir.mir.verifier import verify_module


@T.prim_func
def vec_add(
    A: T.Tensor((1024,), "float16"),
    B: T.Tensor((1024,), "float16"),
    C: T.Tensor((1024,), "float16"),
):
    with T.task("vadd", grid=(2, 2), core_type="AIV") as (bid, lane):
        A_UB = T.alloc.ub((128,), "float16")
        B_UB = T.alloc.ub((128,), "float16")
        T.copy(A[bid], A_UB)
        T.copy(B[bid], B_UB)
        C_UB = T.compute.add(A_UB, B_UB)
        T.copy(C_UB, C[bid])


@T.prim_func
def broadcast_pipe(A: T.Tensor((1024,), "float16")):
    qk_pipe = T.BroadcastPipe(shape=(128,), capacity=2, fanout=2, bind="same_cv_group")
    p_pipe = T.QueuePipe(shape=(128,), capacity=2, producers=2, bind="same_cv_group")
    with T.task("qk", grid=(1,), core_type="AIC") as bid:
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A[bid], A_L1)
        T.copy(A_L1, qk_pipe)
        qk_pipe.push(token=bid)
    with T.task("sfmx", grid=(1, 2), core_type="AIV") as (bid, lane):
        qk_pipe.pop(token=bid, consumer=lane)
        T.compute.broadcast(qk_pipe[0:128], axis=0)
        T.copy(qk_pipe[0:128], p_pipe)
        p_pipe.push(token=bid)


def test_dsl_lowers_task_alloc_and_ops_to_mir():
    module = dsl_to_mir(vec_add)
    func = module.funcs[0]
    assert [arg.name for arg in func.args] == ["A", "B", "C"]
    task = func.body[0]
    assert isinstance(task, TaskOp)
    assert task.attrs["core_type"] == "AIV"
    assert [node.op for node in task.body if isinstance(node, MirOp)] == [
        "ts.alloc",
        "ts.alloc",
        "ts.copy",
        "ts.copy",
        "ts.add",
        "ts.copy",
    ]


@T.prim_func
def api_transfer_destinations(A: T.Tensor((32, 32), "float16"), G: T.Tensor((32, 32), "float32")):
    with T.task("transfer", grid=(1,), core_type="MIX") as bid:
        L1 = T.alloc.l1((16, 16), "float16")
        C = T.alloc.l0c((16, 16), "float32")
        T.compute.data_copy(A[4:8, 8:24], dst=L1[0:4, 0:16], overload="nd2nz",
                            n_value=4, d_value=16, src_d_value=32, dst_nz_c0_stride=16)
        T.compute.fixpipe(C[0:4, 0:16], dst=G[4:8, 8:24], m_size=4, n_size=16,
                          src_stride=16, dst_stride=32, nd_num=1, src_nd_stride=0, dst_nd_stride=0)
        U = T.alloc.ub((4, 16), "float32")
        T.compute.data_copy_pad(G[4:8, 8:24], dst=U, block_count=4, block_len=64, src_stride=64)


def test_explicit_api_destination_preserves_slice_write_and_raw_dependency():
    from core.common.entity import CoreUnit, MemLoc

    module = dsl_to_mir(api_transfer_destinations)
    verify_module(module)
    func = module.funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    events = EventEvaluator(execution_plan=plan, retain_events=True).run_func(func).events
    copy, fix, pad = [e for e in events if e.op_code.value in {'data_copy', 'fixpipe', 'data_copy_pad'}]
    assert [e.resource.unit for e in (copy, fix, pad)] == [CoreUnit.AIC_MTE2, CoreUnit.AIC_FIXPIPE, CoreUnit.AIV_MTE2]
    write = fix.writes[0]
    assert (write.base, write.offsets, write.mem_loc) == ('G', (4, 8), MemLoc.GM)
    assert pad.reads[0].storage_key == write.storage_key
    assert any(p.event_id == fix.id and p.kind.value == 'raw' for p in pad.predecessors)


def test_dsl_lowers_broadcast_pipe_push_pop():
    module = dsl_to_mir(broadcast_pipe)
    func = module.funcs[0]
    assert len(func.channels) == 2
    assert func.channels[0].mode == ChannelMode.BROADCAST
    assert func.channels[0].fanout == 2
    assert func.channels[1].producers == 2
    qk, sfmx = func.body
    qk_ops = [node.op for node in qk.body if isinstance(node, MirOp)]
    sfmx_ops = [node.op for node in sfmx.body if isinstance(node, MirOp)]
    assert "ts.channel_push" in qk_ops
    assert "ts.channel_pop" in sfmx_ops


@T.prim_func
def pipe_workspace_handle(A: T.Tensor((1024,), "float16")):
    pipe = T.QueuePipe("workspace_1", shape=(128,), dtype="float16", capacity=1, bind="same_cv_group")
    with T.task("producer", grid=(1,), core_type="AIC") as bid:
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A[0], A_L1)
        T.copy(A_L1, pipe[0:128])
        pipe.push(token=bid)


@T.prim_func
def assigned_pipe_workspace_handle(A: T.Tensor((1024,), "float16")):
    pipe = T.QueuePipe("workspace_2", shape=(128, 64), dtype="float16", capacity=1, bind="same_cv_group")
    with T.task("producer", grid=(1,), core_type="AIC") as bid:
        A_L1 = T.alloc.l1((64,), "float16")
        WS = pipe[0:128, 0:64]
        T.copy(A_L1, WS[0:1, 0:64])
        pipe.push(token=bid)


@T.prim_func
def legacy_pipe_workspace_handle(A: T.Tensor((1024,), "float16")):
    pipe = T.QueuePipe(capacity=1, bind="same_cv_group")
    with T.task("producer", grid=(1,), core_type="AIC") as bid:
        WS = pipe.workspace(token=bid, shape=(128,), dtype="float16", mem_loc="GM", workspace_slot=0)
        T.copy(A[0], WS)


@pytest.mark.parametrize(("definition", "action", "error"), [
    ("T.Pipe()", "", "T.Pipe was removed"),
    ("T.QueuePipe(stage_count=3)", "", "stage_count"),
    ('T.QueuePipe("x", "y")', "", "positional"),
    ("T.QueuePipe(unknown=1)", "", "unknown"),
    ("T.QueuePipe(producers=1.5)", "", "positive integers"),
    ("T.QueuePipe(fanout=2)", "", "fanout must be 1"),
    ("T.BroadcastPipe(fanout=1)", "", "at least two"),
    ("T.QueuePipe()", "p.push(fanout=1)", "requires a BroadcastPipe"),
    ("T.BroadcastPipe()", "p.push(fanout=0)", "integer in"),
    ("T.BroadcastPipe()", "p.push(fanout=3)", "integer in"),
    ("T.BroadcastPipe()", "p.push(fanout=True)", "integer in"),
    ("T.QueuePipe(ordered_tokens=True)", "", "requires fixed_slots=True"),
    ("T.BroadcastPipe(fixed_slots=True, ordered_tokens=1)", "", "must be a boolean"),
    ("T.QueuePipe(fixed_slots=True)", "p.push(1)", "slot"),
    ("T.QueuePipe(fixed_slots=True)", "p.push(1, slot=-1)", "nonnegative"),
    ("T.QueuePipe()", "p.push(1, slot=0)", "slot"),
    ("T.QueuePipe()", "p.push(1, workspace_slot=0)", "workspace_slot"),
    ("T.QueuePipe()", "p.push(1, generation=0)", "generation"),
    ("T.QueuePipe()", "p.push(value=x)", "value"),
    ("T.QueuePipe()", "p.pop(1, shape=(16,))", "shape"),
    ("T.QueuePipe()", "p.pop(1, 0)", "positional"),
    ("T.QueuePipe()", "p.push(*(1, 2))", "positional"),
    ("T.QueuePipe()", "T.copy(x, p[0:4])", "single-slot shape"),
    ("T.QueuePipe()", "p.pop(consumer=0)", "consumer"),
    ("T.BroadcastPipe()", "p.pop(1)", "consumer"),
    ("T.BroadcastPipe()", "p.pop(1, consumer=True)", "integer reader ID"),
    ("T.QueuePipe()", "T.copy(p.pop(), x)", "synchronization statements"),
    ("T.QueuePipe()", "v = p.pop()", "synchronization statement"),
    ("T.QueuePipe(shape=(8,))", "v = p.view(shape=())", "non-empty sequence"),
    ("T.QueuePipe(shape=(8,))", "v = p.view(shape=(0,))", "positive integers"),
    ("T.QueuePipe(shape=(8,))", "v = p.view(strides=(True,))", "positive integers"),
    ("T.QueuePipe(shape=(8,))", "v = p.view(strides=(1, 1))", "same rank"),
    ("T.QueuePipe(shape=(8,))", "v = p.view(dtype='garbage')", "not supported"),
    ("T.QueuePipe(shape=(8,))", "T.copy(x, p.view()[:])", "assigned to a name"),
    ("T.QueuePipe()", "v = p.view(shape=(8,))", "single-slot shape"),
    ("T.QueuePipe(fixed_slots=True)", "p.pop(stage=-1)", "nonnegative integer"),
    ("T.QueuePipe(fixed_slots=True)", "p.pop(stage=True)", "nonnegative integer"),
    ("T.QueuePipe()", "p.pop(stage=1)", "single-producer fixed-slot QueuePipe"),
    ("T.BroadcastPipe(fixed_slots=True)", "p.pop(stage=1, consumer=0)", "single-producer"),
    ("T.QueuePipe(producers=2, fixed_slots=True)", "p.push(stage=1, slot=0)", "single-producer"),
])
def test_pipe_rejects_invalid_dsl(monkeypatch, definition, action, error):
    source = f"def kernel():\n    p = {definition}\n    {action}\n"
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    with pytest.raises(ValueError, match=error):
        dsl_to_mir(broadcast_pipe)


def test_pipe_defaults_and_fixed_slot_signatures(monkeypatch):
    source = """def kernel():
    q = T.QueuePipe()
    p = T.BroadcastPipe("tiles", fixed_slots=True)
    q.push()
    q.pop()
    p.push(5, slot=0)
    p.pop(token=5, consumer=0)
    p.pop(5, consumer=1)
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(broadcast_pipe).funcs[0]
    q, p = func.channels
    assert (q.attrs["workspace"], q.capacity, q.fanout) == ("q", 1, 1)
    assert (p.attrs["workspace"], p.capacity, p.producers) == ("tiles", 2, 1)
    assert [op.attrs["token"] for op in func.body] == [0, 0, 5, 5, 5]
    assert func.body[2].attrs["workspace_slot"] == 0
    assert all(not op.outputs for op in func.body)


def test_dsl_lowers_pipe_workspace_as_copy_handle():
    module = dsl_to_mir(pipe_workspace_handle)
    func = module.funcs[0]
    assert func.channels[0].attrs["workspace"] == "workspace_1"
    task = module.funcs[0].body[0]
    copy_to_ws = [node for node in task.body if isinstance(node, MirOp) and node.op == "ts.copy"][-1]

    assert copy_to_ws.outputs[0].attrs["workspace"] == "workspace_1"
    assert copy_to_ws.outputs[0].attrs["workspace_handle"] is True
    assert "token" not in copy_to_ws.outputs[0].attrs
    assert "workspace_slot" not in copy_to_ws.outputs[0].attrs


def test_dsl_preserves_pipe_workspace_attrs_through_assignment():
    module = dsl_to_mir(assigned_pipe_workspace_handle)
    func = module.funcs[0]
    task = func.body[0]
    copy_to_ws = [node for node in task.body if isinstance(node, MirOp) and node.op == "ts.copy"][0]

    assert func.channels[0].attrs["workspace"] == "workspace_2"
    assert copy_to_ws.outputs[0].origin_name == "pipe"
    assert copy_to_ws.outputs[0].attrs["workspace"] == "workspace_2"
    assert copy_to_ws.outputs[0].attrs["workspace_handle"] is True
    assert copy_to_ws.outputs[0].attrs["shape"] == [1, 64]


def test_dsl_rejects_legacy_pipe_workspace_spelling():
    with pytest.raises(NotImplementedError, match=r"pipe\.workspace\(\.\.\.\) was removed"):
        dsl_to_mir(legacy_pipe_workspace_handle)


def test_compute_view_of_ordinary_tensor_keeps_its_view_operation():
    @T.prim_func
    def kernel():
        with T.task("reader", grid=(1,), core_type="AIV"):
            src = T.alloc.ub((16,), "float32")
            row = T.compute.view(src, shape=(4,), offsets=(2,))

    module = dsl_to_mir(kernel)
    verify_module(module)
    alloc, view = module.funcs[0].body[0].body
    assert (alloc.op, view.op) == ("ts.alloc", "ts.view")
    assert (view.inputs[0].name, view.outputs[0].name) == ("src", "row")
    assert (view.attrs["offsets"], view.attrs["sizes"]) == ([2], [4])


def test_open_slice_uses_copy_hint_for_direct_pipe_and_layout_for_named_view():
    @T.prim_func
    def kernel(out: T.Tensor((8,), "float16")):
        p = T.QueuePipe(shape=(16,))
        with T.task("copy", grid=(1,)):
            view = p.view()
            T.copy(p[4:], out)
            T.copy(view[4:], out)

    copies = dsl_to_mir(kernel).funcs[0].body[0].body
    assert [(op.effects[0].region.offsets, op.effects[0].region.sizes) for op in copies] == [
        ((4,), (4,)), ((4,), (12,)),
    ]


@pytest.mark.parametrize("mem_loc", ["GM", "L1", "UB"])
def test_pipe_views_lower_to_typed_accesses_on_the_original_slot(monkeypatch, mem_loc):
    source = f'''def kernel(A: T.Tensor((4, 8), "float16")):
    p = T.QueuePipe("tiles", shape=(4, 8), dtype="float32", mem_loc="{mem_loc}", fixed_slots=True)
    with T.task("reader", grid=(1,)) as i:
        READY = 1
        p.pop(0)
        previous = p.view(dtype="float16")
        p.pop(1, stage=READY)
        tile_shape = (4, 4)
        row_strides = (16, 1)
        padded = p.view(shape=tile_shape, strides=row_strides)
        rows = padded[1:4]
        T.copy(previous, A)
        T.copy(rows[1:2, 2:4], A)
        T.copy(A, p)
'''
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    task = dsl_to_mir(broadcast_pipe).funcs[0].body[0]
    assert [op.op for op in task.body] == ["ts.channel_pop", "ts.channel_pop", "ts.copy", "ts.copy", "ts.copy"]
    previous = task.body[2].effects[0].region
    padded = task.body[3].effects[0].region
    direct = task.body[4].effects[1].region
    for region in (previous, padded, direct):
        assert (region.base, region.attrs["channel"], region.attrs["workspace"]) == ("p", "p", "tiles")
        assert region.attrs["workspace_handle"] and region.mem_loc.value == mem_loc
    assert (previous.offsets, previous.sizes, previous.dtype) == ((0, 0), (4, 8), "float16")
    assert previous.attrs["raw_shape"] == [4, 8] and "physical_strides" not in previous.attrs
    assert (previous.attrs["token"], previous.attrs["stage"]) == (0, 0)
    assert (padded.attrs["token"], padded.attrs["stage"]) == (1, 1)
    assert (padded.offsets, padded.sizes, padded.dtype) == ((2, 2), (1, 2), "float32")
    assert (padded.attrs["raw_shape"], padded.attrs["physical_strides"]) == ([4, 4], [16, 1])
    assert direct.sizes == (4, 8) and direct.dtype == "float32"


def test_vf_reads_sliced_pipe_view_at_slot_relative_offset():
    @T.prim_func
    def kernel():
        p = T.QueuePipe(shape=(4, 8), dtype="float32", mem_loc="UB")
        with T.task("vf", grid=(1,)) as i:
            p.pop(i)
            view = p.view(shape=(4, 4), strides=(6, 1), dtype="float16")
            rows = view[1:4, :]
            reg = T.alloc.reg((2,), "float16")
            with T.vf():
                T.vinst.vlds(reg, rows[1:2, 1:3])

    task = dsl_to_mir(kernel).funcs[0].body[0]
    assert [op.op for op in task.body] == ["ts.channel_pop", "ts.alloc", "ts.vf"]
    effect, = task.body[-1].effects
    region = effect.region
    assert effect.kind is EffectKind.READ
    assert (region.base, region.dtype, region.offsets, region.sizes) == ("p", "float16", (2, 1), (1, 2))
    assert region.attrs["physical_strides"] == [6, 1]
    assert region.attrs["token"] == "i"


@pytest.mark.parametrize(("field", "dimension"), [
    ("shape", "i - 1"), ("strides", "i / 2 + 1.5"), ("shape", "i == 0"),
])
def test_pipe_view_rejects_invalid_dimensions_after_task_binding(monkeypatch, field, dimension):
    source = f'''def kernel():
    p = T.QueuePipe(shape=(4,))
    with T.task("producer", grid=(1,), core_type="AIV") as i:
        src = T.alloc.ub((1,), "float16")
        view = p.view({field}=({dimension},))
        T.copy(src, view[0:1])
        p.push(i)
    with T.task("consumer", grid=(1,), core_type="AIV") as i:
        p.pop(i)
'''
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(broadcast_pipe).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    with pytest.raises(ValueError, match=f"pipe view {field}.*positive integers"):
        EventEvaluator(execution_plan=plan).run_func(func)


@T.prim_func
def static_if(A: T.Tensor((1024,), "float16")):
    with T.task("static_if", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        if True:
            T.copy(A[bid], A_UB)


@T.prim_func
def dynamic_if(A: T.Tensor((1024,), "float16")):
    with T.task("dynamic_if", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        if bid == 0:
            T.copy(A[bid], A_UB)
        else:
            T.sync.barrier_all()


@T.prim_func
def task_local_symbol_scope(A: T.Tensor((1024,), "float16")):
    pipe = T.QueuePipe(shape=(128,), capacity=2, bind="same_cv_group")
    with T.task("producer", grid=(2,), core_type="AIV") as i:
        token = i
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[i], A_UB)
        T.copy(A_UB, pipe)
        pipe.push(token=token)
    with T.task("consumer", grid=(2,), core_type="AIV") as j:
        token = j
        pipe.pop(token=token)
        T.compute.broadcast(pipe[0:128], axis=0)


@T.prim_func
def fill(A: T.Tensor((1024,), "float16")):
    with T.task("fill", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        T.compute.fill(A_UB, 0.0)


@T.prim_func
def compute_attrs(A: T.Tensor((16, 512), "float32")):
    with T.task("attrs", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((16, 512), "float32")
        row_sum = T.compute.reduce_sum(
            A_UB,
            axis=-1,
            shape=(16, 1),
        )
        T.compute.broadcast(
            row_sum,
            axis=-1,
            shape=(16, 512),
        )


@T.prim_func
def taskless_theo_matmul(
    A: T.Tensor((128, 512), "float16"),
    B: T.Tensor((512, 256), "float16"),
    C: T.Tensor((128, 256), "float16"),
):
    acc = T.compute.gemm(A, B, shape=(128, 256), dtype="float16")
    T.copy(acc, C)


def test_dsl_folds_static_if():
    module = dsl_to_mir(static_if)
    task = module.funcs[0].body[0]
    assert [node.op for node in task.body if isinstance(node, MirOp)] == ["ts.alloc", "ts.copy"]


def test_dsl_preserves_dynamic_if():
    module = dsl_to_mir(dynamic_if)
    task = module.funcs[0].body[0]
    if_node = next(node for node in task.body if isinstance(node, IfOp))
    assert if_node.condition == "bid == 0"
    assert [node.op for node in if_node.then_body if isinstance(node, MirOp)] == ["ts.copy"]
    assert [node.op for node in if_node.else_body if isinstance(node, MirOp)] == ["ts.barrier_all"]


def test_dsl_task_local_symbols_do_not_leak_between_tasks():
    module = dsl_to_mir(task_local_symbol_scope)
    producer, consumer = module.funcs[0].body
    producer_push = next(node for node in producer.body if isinstance(node, MirOp) and node.op == "ts.channel_push")
    consumer_pop = next(node for node in consumer.body if isinstance(node, MirOp) and node.op == "ts.channel_pop")

    assert producer_push.attrs["token"] == "(i)"
    assert consumer_pop.attrs["token"] == "(j)"


def test_dsl_preserves_shape_attrs_for_costmodel():
    module = dsl_to_mir(compute_attrs)
    task = module.funcs[0].body[0]
    reduce_op = next(node for node in task.body if isinstance(node, MirOp) and node.op == "ts.reduce_sum")
    broadcast_op = next(node for node in task.body if isinstance(node, MirOp) and node.op == "ts.broadcast")

    assert reduce_op.attrs["axis"] == -1
    assert broadcast_op.attrs["broadcast_shape"] == [16, 512]


def test_dsl_lowers_compute_fill_as_inplace_vec_op():
    module = dsl_to_mir(fill)
    task = module.funcs[0].body[0]
    fill_op = [node for node in task.body if isinstance(node, MirOp)][1]

    assert fill_op.op == "ts.muls"
    assert fill_op.inputs[0].name == "A_UB"
    assert fill_op.outputs[0].name == "A_UB"


@T.prim_func
def basic_vector_ascend_c_api_entries(A: T.Tensor((256,), "float16")):
    with T.task("basic_vector", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((256,), "float16")
        ln_out = T.compute.ln(A_UB)
        relu_out = T.compute.leaky_relu(ln_out, 0.01)
        dup_out = T.compute.duplicate(0.0, shape=(256,), dtype="float16")
        brcb_out = T.compute.brcb(dup_out)
        copy_out = T.compute.data_copy_ub2ub(brcb_out)
        block_max = T.compute.block_reduce_max(copy_out)
        block_sum = T.compute.block_reduce_sum(block_max)
        whole_max = T.compute.whole_reduce_max(block_sum)
        T.compute.whole_reduce_sum(whole_max)


def test_dsl_lowers_basic_vector_ascend_c_api_entries():
    module = dsl_to_mir(basic_vector_ascend_c_api_entries)
    task = module.funcs[0].body[0]

    assert [node.op for node in task.body if isinstance(node, MirOp)] == [
        "ts.alloc",
        "ts.ln",
        "ts.leaky_relu",
        "ts.duplicate",
        "ts.brcb",
        "ts.data_copy_ub2ub",
        "ts.block_reduce_max",
        "ts.block_reduce_sum",
        "ts.whole_reduce_max",
        "ts.whole_reduce_sum",
    ]


@T.prim_func
def composite_and_high_level_ascend_c_api_entries(A: T.Tensor((256,), "float16")):
    with T.task("vector_apis", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((256,), "float16")
        mask = T.alloc.ub((256,), "uint8")
        src_index = T.alloc.ub((256,), "int32")
        finish = T.alloc.ub((256,), "uint8")
        workspace = T.alloc.ub((4096,), "uint8")
        copied = T.compute.data_copy(A_UB, overload="count", count=256)
        padded = T.compute.data_copy_pad(copied, block_count=1, block_len=16)
        (
            transposed0,
            transposed1,
            transposed2,
            transposed3,
            transposed4,
            transposed5,
            transposed6,
            transposed7,
            transposed8,
            transposed9,
            transposed10,
            transposed11,
            transposed12,
            transposed13,
            transposed14,
            transposed15,
        ) = T.compute.trans_data_to_5hd(
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            padded,
            repeat_times=1,
        )
        selected = T.compute.select_with_bytes_mask(
            transposed0,
            mask,
            workspace,
            scalar=0.0,
            scalar_side="src1",
            first_axis=1,
            src_last_axis=256,
            mask_last_axis=256,
        )
        exp_out = T.compute.exp(selected, workspace, taylor_expand_level=2, cal_count=256)
        sigmoid_out = T.compute.sigmoid(exp_out, workspace, cal_count=256)
        swish_out = T.compute.swish(sigmoid_out, data_size=256, scalar_value=1.0)
        power_out = T.compute.power(swish_out, sigmoid_out, cal_count=256)
        power_scalar = T.compute.power(power_out, 2.0, workspace, cal_count=256)
        reduced = T.compute.reduce_sum(
            power_scalar,
            workspace,
            overload="high_level",
            src_shape=[1, 256],
            src_inner_pad=False,
        )
        softmax_out = T.compute.softmax(reduced, workspace, tiling="tiling", shape_info="shape_info")
        stats_out, stats_sum, stats_max = T.compute.softmax(
            power_out,
            workspace,
            tiling="stats_tiling",
            shape_info="stats_shape_info",
            stats_shape=(1,),
            stats_dtype="float32",
        )
        flash_out, flash_sum, flash_max = T.compute.softmax_flash_v2(
            softmax_out,
            workspace,
            tiling="flash_tiling",
            shape_info="flash_shape_info",
            stats_shape=(1,),
            stats_dtype="float32",
        )
        flash_update, exp_sum, max_out, exp_max = T.compute.softmax_flash_v2(
            stats_out,
            stats_sum,
            stats_max,
            workspace,
            tiling="update_tiling",
            shape_info="update_shape_info",
            stats_shape=(1,),
            stats_dtype="float32",
        )
        sorted_values, sorted_indices = T.compute.sort(
            flash_update,
            src_index,
            workspace,
            count=256,
        )
        topk_values, topk_indices = T.compute.topk(
            sorted_values,
            sorted_indices,
            finish,
            workspace,
            k=16,
            topk_tiling="topk_tiling",
            outter=1,
            inner=256,
            n=256,
        )
        T.compute.sync_all()

    with T.task("cube_apis", grid=(1,), core_type="AIC") as bid:
        C_L0 = T.alloc.l0c((16, 16), "float32")
        fixpipe_workspace = T.alloc.l1((16,), "uint64")
        T.compute.fixpipe(
            C_L0,
            fixpipe_workspace,
            shape=(16, 16),
            dtype="float16",
            mem_loc="GM",
            format="NZ",
            n_size=16,
            m_size=16,
            src_stride=16,
            dst_stride=16,
            quant_pre="VDEQF16",
        )
        T.compute.set_load_data_repeat(repeat_stride=1, repeat_time=1, repeat_mode=0, dst_stride=1)


def test_dsl_lowers_composite_and_high_level_ascend_c_api_interfaces():
    module = dsl_to_mir(composite_and_high_level_ascend_c_api_entries)
    verify_module(module)
    vector_task, cube_task = module.funcs[0].body

    assert [node.op for node in vector_task.body if isinstance(node, MirOp)] == [
        "ts.alloc",
        "ts.alloc",
        "ts.alloc",
        "ts.alloc",
        "ts.alloc",
        "ts.data_copy",
        "ts.data_copy_pad",
        "ts.trans_data_to_5hd",
        "ts.select_with_bytes_mask",
        "ts.exp_with_tmp",
        "ts.sigmoid_with_tmp",
        "ts.swish",
        "ts.power",
        "ts.power_tensor_scalar_with_tmp",
        "ts.reduce_sum_ascend_c_with_tmp",
        "ts.softmax_with_tmp",
        "ts.softmax_with_stats_tmp",
        "ts.softmax_flash_v2_with_tmp",
        "ts.softmax_flash_v2_update_with_tmp",
        "ts.sort",
        "ts.topk_ascend_c",
        "ts.sync_all",
    ]
    assert [node.op for node in cube_task.body if isinstance(node, MirOp)] == [
        "ts.alloc",
        "ts.alloc",
        "ts.fixpipe_with_tmp",
        "ts.set_load_data_repeat",
    ]
    stats = next(node for node in vector_task.body if isinstance(node, MirOp) and node.op == "ts.softmax_with_stats_tmp")
    flash = next(
        node
        for node in vector_task.body
        if isinstance(node, MirOp) and node.op == "ts.softmax_flash_v2_update_with_tmp"
    )
    topk = next(node for node in vector_task.body if isinstance(node, MirOp) and node.op == "ts.topk_ascend_c")
    assert stats.outputs[1].attrs["shape"] == [1]
    assert stats.outputs[1].attrs["dtype"] == "float32"
    assert flash.outputs[1].attrs["shape"] == [1]
    assert flash.outputs[3].attrs["dtype"] == "float16"
    assert topk.outputs[0].attrs["shape"] == [1, 16]
    assert topk.outputs[1].attrs["dtype"] == "int32"
    fixpipe = cube_task.body[2]
    assert fixpipe.outputs[0].attrs["mem_loc"] == "GM"


@T.prim_func
def remaining_ascend_c_interfaces(A: T.Tensor((256,), "float16")):
    with T.task("vector", grid=(1,), core_type="AIV"):
        x = T.alloc.ub((2, 32), "float16")
        mean = T.alloc.ub((2,), "float32")
        variance = T.alloc.ub((2,), "float32")
        gamma = T.alloc.ub((32,), "float32")
        beta = T.alloc.ub((32,), "float32")
        workspace = T.alloc.ub((512,), "uint8")
        norm, rstd = T.compute.normalize(
            mean, variance, x, gamma, beta, workspace,
            epsilon=1e-5, a_length=2, r_length=32, r_length_with_padding=32,
        )
        layer, layer_mean, layer_rstd = T.compute.layer_norm(
            x, gamma, beta, workspace,
            epsilon=1e-5, a_length=2, r_length=32, r_length_with_padding=32,
        )
        block_min = T.compute.block_reduce_min(norm)
        whole_min = T.compute.whole_reduce_min(block_min)
        T.compute.data_cache_clean_and_invalid(whole_min)
        T.compute.set_l2_cache_hint(whole_min, rw_mode="READ", cache_mode="CACHE_MODE_NORMAL")
        T.compute.set_atomic_add()
        T.compute.set_atomic_max()
        T.compute.set_atomic_min()
        T.compute.set_atomic_none()

    with T.task("cube", grid=(1,), core_type="AIC"):
        l1 = T.alloc.l1((16, 16), "float16")
        l0a = T.compute.load_data(l1, overload="3d_v1", shape=(16, 16), mem_loc="L0A")
        l0b = T.compute.load_data_with_transpose(l1, overload="v1", shape=(16, 16), mem_loc="L0B")
        l0c = T.alloc.l0c((16, 16), "float32")
        bias = T.alloc.l1((16,), "float32")
        T.compute.set_fmatrix(16, 16, [0, 0, 0, 0], "RIGHT")
        T.compute.set_hf32(True, 1)
        T.compute.set_hf32_mode("ENABLE")
        T.compute.matmul_set_tensor_a(l0a)
        T.compute.matmul_set_tensor_b(l0b)
        T.compute.matmul_set_bias(bias)
        T.compute.matmul_set_org_shape(16, 16, 16)
        T.compute.matmul_set_single_shape(16, 16, 16)
        acc = T.compute.matmul_iterate(l0a, l0b, l0c)
        out = T.compute.matmul_get_tensor_c(acc, shape=(16, 16), mem_loc="GM")
        all_out = T.compute.matmul_iterate_all(l0a, l0b, l0c, shape=(16, 16), mem_loc="GM")
        T.compute.matmul_wait_iterate_all()
        T.compute.matmul_end()


@T.prim_func
def schema_effect_regression_ops(A: T.Tensor((256,), "float16")):
    with T.task("vector", grid=(1,), core_type="AIV"):
        src = T.alloc.ub((256,), "float16")
        cumsum = T.compute.cumsum(src)
        block_min = T.compute.block_reduce_min(cumsum)
        T.compute.whole_reduce_min(block_min)


@T.prim_func
def schema_attr_regression_ops(
    A: T.Tensor((256,), "float16"),
    I: T.Tensor((256,), "int32"),
):
    with T.task("vector", grid=(1,), core_type="AIV"):
        src = T.alloc.ub((256,), "float16")
        idx = T.alloc.ub((256,), "int32")
        sorted_src = T.compute.sort32(src, idx, repeat_time=8)
        value, index = T.compute.extract(sorted_src, repeat_time=4)
        T.compute.arith_progression(0, 1, shape=(128,), dtype="int32", count=128)


@T.prim_func
def tensor_name_alias(A: T.Tensor((256,), "float16")):
    with T.task("vector", grid=(1,), core_type="AIV"):
        B = A
        ub = T.alloc.ub((128,), "float16")
        T.copy(B[0:128], ub)


@T.prim_func
def tensor_slice_alias(A: T.Tensor((256,), "float16")):
    with T.task("vector", grid=(1,), core_type="AIV"):
        B = A[0:128]
        ub = T.alloc.ub((128,), "float16")
        T.copy(B, ub)


def test_dsl_lowers_remaining_ascend_c_interfaces():
    module = dsl_to_mir(remaining_ascend_c_interfaces)
    verify_module(module)
    names = [
        node.op
        for task in module.funcs[0].body
        for node in task.body
        if isinstance(node, MirOp)
    ]
    for expected in {
        "ts.normalize", "ts.layer_norm", "ts.block_reduce_min", "ts.whole_reduce_min",
        "ts.data_cache_clean_and_invalid", "ts.set_l2_cache_hint", "ts.set_atomic_add",
        "ts.set_atomic_max", "ts.set_atomic_min", "ts.set_atomic_none", "ts.load_data",
        "ts.load_data_with_transpose", "ts.set_fmatrix", "ts.set_hf32", "ts.set_hf32_mode",
        "ts.matmul_set_tensor_a", "ts.matmul_set_tensor_b", "ts.matmul_set_bias",
        "ts.matmul_set_org_shape", "ts.matmul_set_single_shape", "ts.matmul_iterate",
        "ts.matmul_get_tensor_c", "ts.matmul_iterate_all", "ts.matmul_wait_iterate_all", "ts.matmul_end",
    }:
        assert expected in names


def test_schema_driven_builder_effects_cover_fixed_min_and_cumsum():
    module = dsl_to_mir(schema_effect_regression_ops)
    verify_module(module)
    ops = {
        node.op: node
        for task in module.funcs[0].body
        for node in task.body
        if isinstance(node, MirOp)
    }

    for name in ("ts.cumsum", "ts.block_reduce_min", "ts.whole_reduce_min"):
        assert [effect.kind for effect in ops[name].effects] == [EffectKind.READ, EffectKind.WRITE]


def test_schema_driven_attrs_cover_simple_ascend_c_ops():
    module = dsl_to_mir(schema_attr_regression_ops)
    verify_module(module)
    ops = {
        node.op: node
        for task in module.funcs[0].body
        for node in task.body
        if isinstance(node, MirOp)
    }

    assert ops["ts.sort32"].attrs["repeat_time"] == 8
    assert ops["ts.sort32"].attrs["pipeline_stage"] is None
    assert ops["ts.extract"].attrs["repeat_time"] == 4
    assert ops["ts.arith_progression"].attrs["first_term"] == 0
    assert ops["ts.arith_progression"].attrs["common_diff"] == 1
    assert ops["ts.arith_progression"].attrs["count"] == 128


@pytest.mark.parametrize("func", [tensor_name_alias, tensor_slice_alias])
def test_dsl_rejects_tensor_alias_assignments(func):
    with pytest.raises(ValueError, match="alias assignment is unsupported"):
        dsl_to_mir(func)


def test_dsl_lowers_taskless_logical_gemm():
    module = dsl_to_mir(taskless_theo_matmul)
    func = module.funcs[0]
    assert [node.op for node in func.body if isinstance(node, MirOp)] == ["ts.gemm", "ts.copy"]
    gemm = func.body[0]
    assert gemm.outputs[0].attrs["mem_loc"].value == "L0C"
    assert gemm.outputs[0].attrs["shape"] == [128, 256]


@T.prim_func
def padded_copy(
    A: T.Tensor((24, 256), "float32"),
    B: T.Tensor((32, 256), "float32"),
):
    with T.task("padded_copy", grid=(1,), core_type="AIC") as bid:
        B_L1 = T.alloc.l1((32, 256), "float32")
        T.copy(A[0:24, 0:256], B_L1[0:32, 0:256], valid_shape=(24, 256))


def test_dsl_lowers_copy_valid_shape_attr():
    module = dsl_to_mir(padded_copy)
    task = module.funcs[0].body[0]
    copy = next(node for node in task.body if isinstance(node, MirOp) and node.op == "ts.copy")

    assert copy.attrs["valid_shape"] == [24, 256]


@T.prim_func
def legacy_task_spelling(A: T.Tensor((1024,), "float16")):
    with T.Task("legacy", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[bid], A_UB)


@T.prim_func
def legacy_tile_spelling(A: T.Tensor((1024,), "float16")):
    with T.task("legacy", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        T.tile.add(A_UB, A_UB)


@T.prim_func
def unsupported_compute_spelling(A: T.Tensor((1024,), "float16")):
    with T.task("legacy", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        T.compute.not_supported_yet(A_UB)


def test_dsl_rejects_legacy_task_spelling():
    with pytest.raises(NotImplementedError, match="T.task"):
        dsl_to_mir(legacy_task_spelling)


def test_dsl_rejects_legacy_tile_namespace():
    with pytest.raises(NotImplementedError, match="Unsupported DSL call"):
        dsl_to_mir(legacy_tile_spelling)


def test_dsl_rejects_unknown_compute_namespace_call_early():
    with pytest.raises(NotImplementedError, match="Unsupported DSL call"):
        dsl_to_mir(unsupported_compute_spelling)
