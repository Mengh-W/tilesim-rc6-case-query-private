# Op Schema Guide

新增或迁移 TileOp 时，不应直接在 AST parser 分支里散写规则。推荐先声明 schema。

## 1. OpDef 字段

```python
OpDef(
    name="ts.mmad",
    inputs=["acc", "a", "b"],
    outputs=["acc"],
    attrs={
        "accumulate": AttrDef("bool", default=True),
        "transpose_a": AttrDef("bool", default=False),
        "transpose_b": AttrDef("bool", default=False),
    },
    effects=[
        Read("a"),
        Read("b"),
        ReadWrite("acc"),
    ],
    core_units=[CoreUnit.CUBE],
    costmodel_key="MMAD",
)
```

`ts.gemm` 用于 L1 输入的 GEMM 建模：

```python
OpDef(
    name="ts.gemm",
    inputs=["a", "b"],
    outputs=["c"],
    attrs={
        "transpose_a": AttrDef("bool", default=False),
        "transpose_b": AttrDef("bool", default=False),
    },
    effects=[
        Read("a"),
        Read("b"),
        Write("c"),
    ],
    core_units=[CoreUnit.CUBE],
    costmodel_key="GEMM",
)
```

## 2. 第一批推荐迁移 op

低风险：

- `copy`
- `view`
- `add/sub/mul/div/exp`
- `reduce_sum/reduce_max/reduce_min`
- `broadcast`

中风险：

- `mmad/gemm`
- `vf_begin/vf_end`
- `barrier/set_flag/wait_flag`

## 3. Attr 规则

优先 typed keyword attrs，不鼓励自由 `config`。

推荐：

```python
T.reduce_sum(dst, src, axis=1)
T.mmad(acc, a, b, accumulate=True)
```

兼容：

```python
T.TileOp.reduce_sum(dst, src, config={"axis": 1})
```

parser 兼容旧 config，但 lowering 到 TS-MIR 后必须转换成 typed attrs。

## 4. Verifier 规则

每个 op schema 至少声明：

- 输入输出数量。
- dtype 规则。
- shape 规则。
- mem_loc 规则。
- effects。
- core unit / costmodel key。
