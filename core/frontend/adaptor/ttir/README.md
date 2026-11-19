# TTIR 前端模块

ENG 与 THEO 共用语法扫描、类型/shape 解析、操作描述、依赖关系和源码位置。
文件名以 `_theo` 结尾的模块负责 THEO 专用的分析范围及循环展开；
共用模块和 ENG 转换模块不加后缀。

| 文件 | 职责 |
| --- | --- |
| `events.py` | `TensorData`、`InstEvent` 公共记录类型，不依赖成本模型 |
| `tensor_parser.py` | 类型/shape、操作数形状查找、搬运类型规范化 |
| `structure.py` | module 行范围、循环结构与布局查询 |
| `loop_analyzer.py` | 共用循环公式与次数分析 |
| `memory_parser.py` | load/store 解析及消费方内存位置推断 |
| `operation_parser.py` | 共用计算、reshape/select/dot/reduce 等操作解析 |
| `parser.py` | 遍历与分派、数据依赖、源行号、完整 module 事件提取 |
| `typed_events.py` | ENG 的精确操作类型覆盖及 TileOp 映射 |
| `ttir_to_ir.py` | ENG 的 TS-MIR 构建 |
| `while_lowering.py` | ENG 支持的 while 规范化 |
| `parser_theo.py` | THEO 的 load→store 窗口及兼容性补 load |
| `loop_expansion_theo.py` | THEO 平坦事件模型的循环展开 |
| `diagnostics.py` | 解析结果日志展示 |
| `ttir_utils.py` | 共用参数、dtype 映射及日志工具 |

## 调用关系

- ENG：`ttir_to_ir` → `typed_events` → `parser`，在共用扫描器上提供精确操作解析回调。
- THEO：`triton_op` → `loop_expansion_theo` → `parser_theo` → `parser`。
- 两者复用 `events`、`tensor_parser`、`memory_parser`、`operation_parser` 和结构/循环工具。

本次拆分保持解析行为不变：共用操作描述保留历史 `inst_name` 标签，
THEO 成本模型继续消费这些标签，ENG 则使用原始操作名或 `TypedEvent.tile_opcode`。
并未将 THEO 的窗口限制套用到 ENG，也未将 ENG 专用的建模能力限制强加给 THEO。
`basic_cost_api` 仍导出公共事件类型供旧调用方使用，类型的唯一定义位于 `events.py`。
旧 `ops/theo/common/adaptors/ttir/` 下只保留算子入口，解析实现不再存放于该目录。

while 规范化返回改写文本及逐行的原始行号映射。ENG 构建 MIR 前将事件位置映射回原文；
before 区域的循环内副本和退出副本使用相同原始行号，合成语句没有原始行号。
瓶颈报告继续使用输入 TTIR 原文，不使用改写文本作为源码。

## ENG 比较与 while 状态

浮点关系比较的 unordered 谓词（包括 `ueq`、`une`）使用对应关系比较 TileOp 的成本，
结果类型保持 BOOL。这是比较指令的成本映射，不代表执行了 NaN 的数值语义。

计数 while 仍转换为 ForOp，但整数循环状态通过现有 MIR `ScalarCarry` 传递：
初值、每轮 yield 和退出状态独立保存，多个 carry 同时更新。before/after/退出副本
使用不同的 SSA 名称；退出时重新求值 before 区域的 forwarded 表达式，通过
`ScalarAssign` 发布结果，后续 for 或计数 while 可直接使用，不需要用户绑定合成名称。
内部 `tilesim.runtime` 标记只在 TTIR 前端使用，静态公式分析不会展开它的循环回边。

后续 while 的运行时上下界支持 signed 有序比较及静态步长；未知或不支持的
标量表达式仍明确报错。NMS 的张量条件仍采用原有最坏迭代次数估计，本修改
不增加张量数值执行能力，也不将该估计变成精确结果。

整数 carry/result 的表达式转换包括 `arith.andi`：常量执行按位与，含运行时状态时
保留 `&` 表达式，由现有 ScalarCarry 求值器消费。仍检查所有整数状态，不因状态
仅用于 store 而跳过未知表达式；沿用现有整数表达式范围，不新增溢出/截断模拟。
