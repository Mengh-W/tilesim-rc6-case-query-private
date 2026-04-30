# LaTeX公式 → 理论极限模型 转换指南

你的任务是将用户提供的LaTeX数学公式，转换为TileSim理论极限模型（TheoreticalOperator）的可运行Python文件。

---

## 转换流程总览

每次转换严格遵循以下 4 步流程：

### 第1步：变量类型分析

分析 LaTeX 公式中每个变量是**张量**还是**标量**。

| 判断依据 | 示例 |
|----------|------|
| 大写字母、有角标维度 | `X`, `W`, `x_i`, `Q`, `K`, `V` → 张量 |
| 希腊字母小写、常数符号 | `α`, `ε`, `γ`, `β`, `σ` → 可能是标量或向量（看上下文） |
| 显式标量 | `0.5`, `√(2/π)`, `1/n` → 标量 |
| 特殊函数参数 | `exp(x)` 中的 x → 跟随原变量类型 |

**交互原则**：能结合背景知识（如 RMSNorm 中的 `γ` 是和特征维度对齐的向量）判断时，向用户确认理解是否正确。无法判断时，列出变量让用户逐一指定类型和形状。

### 第2步：张量默认维度约定

**所有张量默认按二维处理**，除非用户明确要求其他维度。

| 约定 | 规则 |
|------|------|
| 二维 shape | `[ROW, COL]` 或 `[M, N]` 等，每个维度一个符号 |
| 不拍平 | 不使用 `math.prod(input_shapes[0])` 将多维拍成一维 |
| `define_symbol` | 数量 = 所有独立维度名 + 每个独立的 dtype |

**例外**：规约运算的输出某一维变为 1，广播的中间张量按目标 shape 定义。

### 第3步：运算符号 → TensorOp 映射

将 LaTeX 中每个运算符号映射到 `T.TensorOp.*` 操作。如果运算没有直接对应的 TensorOp，分解为多个基础运算的序列。

**遇到无法确认的映射时，向用户确认。**

### 第4步：标量 vs 张量 运算区分

当一种运算同时有标量版本和张量版本时，通过命名区分：

| 张量-张量 | 标量-张量 | LaTeX 示例 |
|-----------|-----------|-----------|
| `add` | `adds` | `y = x + b` → add；`y = x + ε` → adds |
| `sub` | `subs` | `y = x - b` → sub；`y = x - 1` → subs |
| `mul` | `muls` | `y = x₁ * x₂` → mul；`y = α * x` → muls |

**规则**：如果运算的某一侧是标量（shape 为 `[1]` 的 Tensor），使用带 `s` 后缀的版本。

---

## 内存层级与输出约定

### 两条数据流路径

AIC 核（Cube）和 AIV 核（Vector）走不同的内存路径：

```
AIC (Cube) 路径:
  GM 参数 ──→ L1 ──→ L0A / L0B ──→ [CUBE 计算] ──→ L0C ──→ store → GM

AIV (Vector) 路径:
  GM 参数 ──→ UB ──→ [VEC 计算] ──→ store → GM
```

**跨核数据传递**：AIC 的 `gemm` 输出在 `L0C`，如果后续被 AIV 消费（如 FA 中 QK 结果给 softmax），框架自动插入 `L0C → UB` 搬运，无需在 DSL 中显式写 `null_op`。

### 中间张量 MemLoc 选择规则

| 运算发生在哪 | 中间张量 MemLoc | 说明 |
|-------------|----------------|------|
| `gemm` 输出 | `MemLoc.L0C` | AIC Cube 计算结果 |
| 向量 ops（`add, mul, exp, reduce_sum` 等） | `MemLoc.UB` | AIV Vector 计算缓冲 |
| 标量常量（`_one`, `_neg_one`） | `MemLoc.UB` | shape=[1] 的统一缓冲 |
| 函数参数声明 | `MemLoc.GM` | 不参与计算 |

### 关键规则

1. **不要在 GM 参数上计算**：GM 仅用于输入参数声明，计算必须发生在 UB/L0C 上
2. **直接用 `out` 做最后写入 + store**：输出参数 `out` 的 MemLoc 应匹配最后一步计算（向量 op → UB，gemm → L0C），最后直接 `store(out)`。不需要单独创建 `result` / `y_ub` / `down` 等中间张量
3. **不写 `null_op` / `copy`**：跨内存层级的搬运由后端自动补齐
4. **变量命名无需体现内存位置**：MemLoc 已在 Tensor 构造时声明

---

## TensorOp API 速查表

```python
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.common.entity import MemLoc, DType

# 定义符号（运行时动态赋值）
sym1, sym2, ... = T.define_symbol(N)

# 创建张量，默认二维
t = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.XXX)

# 标量常量 — shape=[1] 的 Tensor
one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

# ---- 张量-张量二元运算 (dst, src1, src2) ----
T.TensorOp.add(dst, src1, src2)    # 加法
T.TensorOp.sub(dst, src1, src2)    # 减法
T.TensorOp.mul(dst, src1, src2)    # 逐元素乘
T.TensorOp.div(dst, src1, src2)    # 除法
T.TensorOp.max(dst, src1, src2)    # 逐元素 max
T.TensorOp.min(dst, src1, src2)    # 逐元素 min

# ---- 标量-张量二元运算 (dst, src, scalar_tensor) ----
T.TensorOp.muls(dst, src, scalar)  # 标量乘
T.TensorOp.adds(dst, src, scalar)  # 标量加

# ---- 一元运算 (dst, src) ----
T.TensorOp.abs(dst, src)           # 绝对值
T.TensorOp.exp(dst, src)           # 指数
T.TensorOp.sqrt(dst, src)          # 平方根
T.TensorOp.relu(dst, src)          # ReLU

# ---- 规约运算 (dst, src, config={'reduce_axis': axis}) ----
T.TensorOp.reduce_sum(dst, src, config={'reduce_axis': axis})
T.TensorOp.reduce_max(dst, src, config={'reduce_axis': axis})
T.TensorOp.reduce_min(dst, src, config={'reduce_axis': axis})

# ---- 广播 (dst, src) ----
T.TensorOp.broadcast(dst, src)

# ---- 矩阵乘 (dst, src1, src2, config) ----
# [M,K] @ [K,N] = [M,N]
T.TensorOp.gemm(dst, src1, src2, config={'transpose_B': True/False})

# ---- 标记输出 (src 必须是 UB 或 L0C 上的张量) ----
T.TensorOp.store(src)
```

### 形状约束

| 运算 | 约束 |
|------|------|
| 二元运算 | `src1.shape == src2.shape` 或 `src2` 所有维均为 1（广播标量） |
| 一元运算 | `src.shape == dst.shape` |
| gemm | 仅二维，`[M,K] @ [K,N] = [M,N]`；右矩阵为 `[N,K]` 需 `transpose_B=True` |
| reduce | `dst.shape[reduce_axis] == 1` |
| broadcast | dst 的规约轴维度扩展为目标维度 |

---

## DSL函数模板

```python
# 符号定义：所有维度 + 必要的 dtype
ROW, COL, dtype = T.define_symbol(3)

def my_op(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    # 中间张量 — 按运算类型选 MemLoc（gemm→L0C, 向量op→UB）
    # ...

    # 最后一步写到 out，然后 store
    T.TensorOp.mul(out, x, something)
    T.TensorOp.store(out)
```

**要点**：
- `out` 的 MemLoc 匹配最后一步计算：向量 op 输出用 UB，gemm 输出用 L0C
- 不单独创建 `result` / `y_ub` / `down` 等中间张量来承接最终结果

---

## TheoreticalOperator 类模板

```python
from typing import Any
from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

# ... DSL 函数定义 ...

@op_registry.register(OpType.XXX, BackendType.THEO)
class TheoMyOp(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return my_op   # 或 [dsl1, dsl2] 多阶段

    def _input_check(self):
        shapes = self.op_input.input_shapes
        outputs = self.op_input.output_shapes
        if len(shapes) != expected:
            raise ValueError(f"[TheoOp.{self.__class__.op_name}]: inputs len must be {expected}")
        if len(outputs) != expected_out:
            raise ValueError(f"[TheoOp.{self.__class__.op_name}]: outputs len must be {expected_out}")
        # 维度校验: len(shapes[i]) == 2 等

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        s = self.op_input.input_shapes
        o = self.op_input.output_shapes
        return {
            'ROW': s[0][0],
            'COL': s[0][1],
            'dtype': self.op_input.input_dtypes[0],
        }

    def _adjust_coeff(self, backend_config: BackendConfig):
        """可选：设置拟合系数。不设置默认值，由用户根据实际 profiling 数据填入。"""
        pass

    def _post_fit(self, backend_config: BackendConfig, op_result: OperatorResult) -> OperatorResult:
        """可选：后处理拟合"""
        return op_result
```

### 必须实现的方法

| 方法 | 说明 |
|------|------|
| `operator_dsl` (property) | 返回 DSL 函数引用 |
| `_input_check()` | 校验输入输出数量、维度 |
| `_dynamic_shape_assign()` | 返回 `{符号名: 运行时值}` 字典，键必须与 `define_symbol` 顺序匹配 |
| `_adjust_coeff()` | 可选 | **不设置默认值**，系数由用户根据 profiling 数据填入 |
| `_post_fit()` | 可选，小 shape 额外延迟补偿 |

---

## 典型公式转换示例

### 示例1：SiLU / Swish `\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1+e^{-x}}`

**变量分析**：`x` 是二维张量 `[ROW, COL]`。不存在标量运算 vs 张量运算的选择问题（muls/adds 已是标量-张量，div/mul 是张量-张量）。

**TensorOp 分解**：
- `-x` → `muls` (标量 `_one` 乘 `x_ub`)
- `e^{-x}` → `exp`
- `1 + e^{-x}` → `adds` (标量 `_one` 加张量)
- `1/(1+e^{-x})` → `div` (标量/张量，`_one` shape=[1] 自动 broadcast)
- `x * σ(x)` → `mul` (张量×张量)

```python
ROW, COL, dtype = T.define_symbol(3)

def silu(x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
         out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)):
    sig = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    _one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    T.TensorOp.muls(sig, x, _one)    # -x
    T.TensorOp.exp(sig, sig)         # e^{-x}
    T.TensorOp.adds(sig, sig, _one)  # 1+e^{-x}
    T.TensorOp.div(sig, _one, sig)   # σ(x) = 1/(1+e^{-x})
    T.TensorOp.mul(out, x, sig)      # x * σ(x)
    T.TensorOp.store(out)

@op_registry.register(OpType.Swish, BackendType.THEO)
class TheoSilu(TheoreticalOperator):
    operator_dsl = silu

    def _input_check(self):
        s = self.op_input.input_shapes
        o = self.op_input.output_shapes
        if len(s) != 1: raise ValueError("inputs len must be 1")
        if len(o) != 1: raise ValueError("outputs len must be 1")
        if s[0] != o[0]: raise ValueError("input and output shape must be equal")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes
        return {'ROW': s[0][0], 'COL': s[0][1], 'dtype': self.op_input.input_dtypes[0]}
```

---

### 示例2：矩阵乘 `C = AB`

```python
M, N, K, d_type = T.define_symbol(4)

def matmul_op(
    A: Tensor(shape=[M, K], dtype=d_type, mem_loc=MemLoc.GM),
    B: Tensor(shape=[K, N], dtype=d_type, mem_loc=MemLoc.GM),
    C: Tensor(shape=[M, N], dtype=d_type, mem_loc=MemLoc.L0C),
):
    T.TensorOp.gemm(C, A, B)
    T.TensorOp.store(C)

@op_registry.register(OpType.MatMul, BackendType.THEO)
class TheoMatMul(TheoreticalOperator):
    operator_dsl = matmul_op

    def _input_check(self):
        shapes = self.op_input.input_shapes
        if len(shapes) != 2: raise ValueError("inputs len must be 2")
        if shapes[0][1] != shapes[1][0]: raise ValueError("K dim mismatch")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes
        return {'M': s[0][0], 'N': s[1][1], 'K': s[0][1], 'd_type': self.op_input.input_dtypes[0]}
```

---

### 示例3：线性层+偏置 `y = Wx + b`

**变量分析**：`W` 是 `[M, K]` 权重矩阵，`x` 是 `[K, N]` 输入张量，`b` 是 `[N]` 偏置向量。`W @ x` 用 gemm，`+ b` 用 add（张量-张量，b 会自动广播）。

```python
M, N, K, d_type = T.define_symbol(4)

def addmm_op(
    W: Tensor(shape=[M, K], dtype=d_type, mem_loc=MemLoc.GM),
    x: Tensor(shape=[K, N], dtype=d_type, mem_loc=MemLoc.GM),
    b: Tensor(shape=[N], dtype=d_type, mem_loc=MemLoc.GM),
    out: Tensor(shape=[M, N], dtype=d_type, mem_loc=MemLoc.UB),
):
    mm = Tensor(shape=[M, N], dtype=d_type, mem_loc=MemLoc.L0C)
    T.TensorOp.gemm(mm, W, x)
    T.TensorOp.add(out, mm, b)
    T.TensorOp.store(out)

@op_registry.register(OpType.AddMM, BackendType.THEO)
class TheoAddMM(TheoreticalOperator):
    operator_dsl = addmm_op

    def _input_check(self):
        if len(self.op_input.input_shapes) != 3: raise ValueError("inputs len must be 3")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes
        return {'M': s[0][0], 'N': s[1][1], 'K': s[0][1], 'd_type': self.op_input.input_dtypes[0]}
```

---

### 示例4：Sigmoid `\sigma(x) = \frac{1}{1+e^{-x}}`

```python
ROW, COL, dtype = T.define_symbol(3)

def sigmoid_op(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    _one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    T.TensorOp.muls(out, x, _one)    # -x
    T.TensorOp.exp(out, out)         # e^{-x}
    T.TensorOp.adds(out, out, _one)  # 1 + e^{-x}
    T.TensorOp.div(out, _one, out)   # 1 / (1+e^{-x})
    T.TensorOp.store(out)

@op_registry.register(OpType.Sigmoid, BackendType.THEO)
class TheoSigmoid(TheoreticalOperator):
    operator_dsl = sigmoid_op

    def _input_check(self):
        if len(self.op_input.input_shapes) != 1: raise ValueError("inputs len must be 1")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes
        return {'ROW': s[0][0], 'COL': s[0][1], 'dtype': self.op_input.input_dtypes[0]}
```

---

### 示例5：Softmax `\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}`

**变量分析**：`x` 是 `[ROW, COL]` 二维张量，沿 `COL` 轴做 softmax。输出 `y` 与 `x` 同 shape。

**TensorOp 分解**（数值稳定版）：
- `reduce_max` → 求每行最大值 → `[ROW, 1]`
- `broadcast` → 扩展到 `[ROW, COL]`
- `sub` → `x - max(x)` → `[ROW, COL]`
- `exp` → 指数
- `reduce_sum` → 求和 → `[ROW, 1]`
- `broadcast` → 扩展到 `[ROW, COL]`
- `div` → `exp / sum`

```python
ROW, COL, dtype = T.define_symbol(3)

def softmax_op(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    row_max = Tensor(shape=[ROW, 1], dtype=dtype, mem_loc=MemLoc.UB)
    bc = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.reduce_max(row_max, x, config={'reduce_axis': 1})
    T.TensorOp.broadcast(bc, row_max)
    T.TensorOp.sub(out, x, bc)                                      # x - max
    T.TensorOp.exp(out, out)
    T.TensorOp.reduce_sum(row_max, out, config={'reduce_axis': 1})  # Σexp
    T.TensorOp.broadcast(bc, row_max)
    T.TensorOp.div(out, out, bc)                                    # exp / Σexp
    T.TensorOp.store(out)

@op_registry.register(OpType.Softmax, BackendType.THEO)
class TheoSoftmax(TheoreticalOperator):
    operator_dsl = softmax_op

    def _input_check(self):
        s = self.op_input.input_shapes
        if len(s) != 1: raise ValueError("inputs len must be 1")
        if len(s[0]) != 2: raise ValueError("input must be 2D")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes[0]
        return {'ROW': s[0], 'COL': s[1], 'dtype': self.op_input.input_dtypes[0]}
```

---

### 示例6：RMSNorm `\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum x_i^2}} \cdot \gamma`

**变量分析**：`x` 是 `[ROW, COL]`，`γ` 是 `[COL]` 向量（与特征维度对齐）。`1/n` 是标量。

**TensorOp 分解**：
- `x²` → `mul`（张量×张量）
- `Σx²` → `reduce_sum`（沿最后一维） → `[ROW, 1]`
- `(1/n)·Σx²` → `muls`（标量×向量）
- `√(...)` → `sqrt`
- `x / √(...)` → 需要 `broadcast` 后 `div`
- `* γ` → `mul`（广播）

```python
ROW, COL, dtype_x, dtype_gamma = T.define_symbol(4)

def rms_norm_op(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB),
):
    sq = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    reduce = Tensor(shape=[ROW, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    ones = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    bc = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)

    T.TensorOp.mul(sq, x, x)
    T.TensorOp.reduce_sum(reduce, sq, config={'reduce_axis': -1})
    T.TensorOp.muls(reduce, reduce, ones)    # (1/n) * Σx²
    T.TensorOp.sqrt(reduce, reduce)
    T.TensorOp.div(reduce, ones, reduce)     # 1/sqrt = rstd
    T.TensorOp.broadcast(bc, reduce)
    T.TensorOp.mul(sq, bc, x)                # x / sqrt(...)
    T.TensorOp.mul(out, sq, gamma)           # * γ
    T.TensorOp.store(out)

@op_registry.register(OpType.RmsNorm, BackendType.THEO)
class TheoRMSNorm(TheoreticalOperator):
    operator_dsl = rms_norm_op

    def _input_check(self):
        if len(self.op_input.input_shapes) != 2: raise ValueError("inputs len must be 2")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes
        return {
            'ROW': s[0][0], 'COL': s[0][1],
            'dtype_x': self.op_input.input_dtypes[0],
            'dtype_gamma': self.op_input.input_dtypes[1],
        }
```

---

### 示例7：LayerNorm `\text{LayerNorm}(x) = \frac{x - E[x]}{\sqrt{\text{Var}[x] + \epsilon}} \cdot \gamma + \beta`

**变量分析**：`x` 是 `[ROW, COL]`，`γ`, `β` 是 `[COL]` 向量。`E[x]` 和 `Var[x]` 沿最后一维计算。ε 是标量。

```python
ROW, COL, dtype = T.define_symbol(3)

def layer_norm_op(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype, mem_loc=MemLoc.GM),
    beta: Tensor(shape=[COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    ones = Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.UB)
    mean = Tensor(shape=[ROW, 1], dtype=dtype, mem_loc=MemLoc.UB)
    bc = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    var = Tensor(shape=[ROW, 1], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.reduce_sum(mean, x, config={'reduce_axis': 1})     # Σx
    T.TensorOp.broadcast(bc, mean)
    T.TensorOp.sub(out, x, bc)                                     # x - E[x]
    T.TensorOp.mul(bc, out, out)                                   # (x-μ)²
    T.TensorOp.reduce_sum(var, bc, config={'reduce_axis': 1})      # Σ(x-μ)²
    T.TensorOp.sqrt(var, var)                                      # √Var
    T.TensorOp.div(mean, ones, var)                                # 1/√Var
    T.TensorOp.broadcast(bc, mean)
    T.TensorOp.mul(out, out, bc)                                   # (x-μ)/√Var
    T.TensorOp.mul(out, out, gamma)                                # *γ
    T.TensorOp.add(out, out, beta)                                 # +β
    T.TensorOp.store(out)

@op_registry.register(OpType.LayerNorm, BackendType.THEO)
class TheoLayerNorm(TheoreticalOperator):
    operator_dsl = layer_norm_op

    def _input_check(self):
        if len(self.op_input.input_shapes) != 3: raise ValueError("inputs len must be 3")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes
        return {'ROW': s[0][0], 'COL': s[0][1], 'dtype': self.op_input.input_dtypes[0]}
```

---

### 示例8：FlashAttention `\text{Attention}(Q,K,V) = \text{softmax}(QK^\top)V`

**变量分析**：`Q: [S1, D1]`, `K: [D1, S2]`（注意 K 已转置好的布局）, `V: [S2, D2]`。输出 `[S1, D2]`。

**TensorOp 分解**：gemm(Q,K) → 在 L0C 上做 softmax → gemm(attn,V) → store

```python
S1, S2, D1, D2, dtype = T.define_symbol(5)

def flash_attention_op(
    q: Tensor(shape=[S1, D1], dtype=dtype, mem_loc=MemLoc.GM),
    k: Tensor(shape=[D1, S2], dtype=dtype, mem_loc=MemLoc.GM),
    v: Tensor(shape=[S2, D2], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[S1, D2], dtype=dtype, mem_loc=MemLoc.L0C),
):
    qk = Tensor(shape=[S1, S2], dtype=dtype, mem_loc=MemLoc.L0C)
    attn = Tensor(shape=[S1, S2], dtype=dtype, mem_loc=MemLoc.UB)
    row_val = Tensor(shape=[S1, 1], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(qk, q, k)
    T.TensorOp.reduce_max(row_val, qk, config={'reduce_axis': 1})
    T.TensorOp.broadcast(attn, row_val)
    T.TensorOp.sub(attn, qk, attn)                                 # QK - max
    T.TensorOp.exp(attn, attn)
    T.TensorOp.reduce_sum(row_val, attn, config={'reduce_axis': 1})
    T.TensorOp.broadcast(attn, row_val)
    T.TensorOp.div(attn, attn, attn)                               # weights
    T.TensorOp.gemm(out, attn, v)                                  # attn @ V
    T.TensorOp.store(out)

@op_registry.register(OpType.FlashAttention, BackendType.THEO)
class TheoFlashAttention(TheoreticalOperator):
    operator_dsl = flash_attention_op

    def _input_check(self):
        s = self.op_input.input_shapes
        if len(s) != 3: raise ValueError("inputs len must be 3")
        if s[0][1] != s[1][0]: raise ValueError("D1 must be equal")
        if s[1][1] != s[2][0]: raise ValueError("S2 must be equal")
        if s[2][1] != self.op_input.output_shapes[0][1]: raise ValueError("D2 must be equal")

    def _dynamic_shape_assign(self):
        s = self.op_input.input_shapes
        return {'S1': s[0][0], 'D1': s[0][1], 'S2': s[1][1], 'D2': s[2][1],
                'dtype': self.op_input.input_dtypes[0]}
```

**关键点**：
- K 是 `[D1, S2]` 布局，gemm 直接 `[S1,D1] @ [D1,S2] = [S1,S2]`，无需转置
- 如果 K 是 `[S2, D1]` 布局，gemm 需加 `config={'transpose_B': True}`
- gemm 输出在 L0C，被 AIV softmax 消费时框架自动插入搬运

---

## 文件放置位置

| 算子类型 | 目录 |
|---------|------|
| 简单一元/二元运算 | `ops/theoretical_model/basic_vec_op/` |
| 矩阵乘 | `ops/theoretical_model/cube_op/` |
| 向量融合算子（softmax, norm, gelu, silu 等） | `ops/theoretical_model/vector_fused_op/` |
| CV 融合算子（flash_attention, addmm 等） | `ops/theoretical_model/cv_fused_op/` |
| 全新类别 | 在 `ops/theoretical_model/` 下新建子目录 |

---

## 公式类型 → OpType 速查表

| LaTeX 公式 | OpType | CoreType |
|-----------|--------|----------|
| `y = x₁ + x₂`, `y = x₁ - x₂` | Add | AIV |
| `y = x₁ · x₂` | Mul | AIV |
| `y = x₁ / x₂` | Div | AIV |
| `y = max(x₁, x₂)`, `y = min(x₁, x₂)` | Max, Min | AIV |
| `y = |x|` | Abs | AIV |
| `y = √x` | Sqrt | AIV |
| `y = max(0, x)` | Relu | AIV |
| `y = Σᵢ xᵢ` | ReduceSum | AIV |
| `C = A·B` | MatMul | AIC |
| `y = Wx + b` | AddMM | MIX |
| `σ(x) = 1/(1+e⁻ˣ)` | Sigmoid | AIV |
| `softmax(xᵢ) = eˣⁱ/Σeˣ` | Softmax | AIV |
| `SiLU(x) = x·σ(x)` | Swish | AIV |
| `RMSNorm(x) = x/√(Σx²/n)·γ` | RmsNorm | AIV |
| `LayerNorm(x) = (x-E[x])/√(Var+ε)·γ+β` | LayerNorm | AIV |
| `GELU(x) = x·Φ(x)` | Gelu | AIV |
| `SwiGLU(x) = SiLU(x_gate)⊙x_up` | Swiglu | AIV |
| `Attention(Q,K,V) = softmax(QKᵀ)V` | FlashAttention | MIX |
| `RoPE(x) = x·cosθ + rot(x)·sinθ` | RotaryPositionEmbedding | AIV |

如果公式无法映射到已有 OpType，取语义最接近的注册，或告知用户需要新建 OpType。

---

## 验证

```bash
# 导入测试
python -c "from ops.theoretical_model.<dir>.<file> import <ClassName>; print('OK')"

# 运行预测
python -c "
from core.common import op_registry, DType, BackendType, OpType
from core.common.op_registry import init_registry
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam
init_registry()
inp = OperatorInput(
    accelerator='core/config/arc_config/910B1/910B1.yaml',
    input_shapes=[[2048, 4096]],
    output_shapes=[[2048, 4096]],
    input_dtypes=[DType.FP16],
    output_dtypes=[DType.FP16],
    aic_core_num=1, aiv_core_num=1,
    param=OperatorExtraParam(),
)
r = op_registry.get_handler(OpType.Swish, BackendType.THEO)(inp).run()
print(f'latency={r.latency:.4f} us')
"
```

---

## 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `define_symbol` 键不匹配 | 符号名和 `_dynamic_shape_assign` 返回值不一致 | 确保顺序和命名完全一致 |
| shape mismatch | 中间张量形状错误 | 跟踪每步变换：二元保持、reduce 变 1、broadcast 扩展 |
| gemm shape error | 右矩阵布局不符 | `[N,K]` → 加 `transpose_B=True` |
| 标量/向量运算选错 | 没区分 S 后缀 | 标量 op 用 `adds`/`muls`，张量 op 用 `add`/`mul` |
| GM 上直接计算 | 直接对 GM 参数做 TensorOp | 总是创建 UB/L0C 中间张量，最后 store |
| 重复注册同一 OpType | 两个模型注册相同 OpType | 检查 `@op_registry.register()` 的参数 |
| `OpType.from_str` 失败 | 名称不在 desc 集合 | 确认输入名称对标 OpType 的 desc |

---

## Skill 自更新机制

在使用本 Skill 的过程中，可能会遇到当前指南未覆盖或描述有误的情况。遇到时遵循以下流程：

1. **定位问题**：确认是 Skill 中哪个规则/表格/示例与实际行为不符
2. **总结修改点**：列出需要新增、修改或删除的具体内容（哪个章节、哪个表格、哪条规则）
3. **询问用户**：将修改建议提交给用户，询问是否需要更新到 Skill 文件中
4. **执行更新**：仅在用户确认后，修改 `skills/modeling/latex-to-theo.md`

常见触发自更新的场景：
- 发现新的 TensorOp 或内存层级未在 API 速查表中列出
- 某类 LaTeX 公式的分解方式需要补充
- 已有示例代码的 Bug 修正
- 形状约束规则需要细化
