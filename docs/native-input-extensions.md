# A2/A3 工程模型输入扩展

## RmsNorm

支持 extra_param.epsilon（hanguang workload.attrs 的 epsilon/eps 会映射到此处），也支持 input_dict.epsilon。值需为非负有限数值，不能为 bool。epsilon 不改变现有 DSL 加法、开方、除法的工作量，改变其值不会改变预测时延。

形状接口支持原有 x/gamma 两输入、x/gamma/epsilon 三输入，以及原有五输入形式。第三输入 epsilon 支持标量 [] 或 [1]，其 dtype 用于 DSL 中 epsilon 的搬运和类型转换。只提供 epsilon 属性不要求额外张量。

## MatMul

A2/A3 支持 NN、NT、TN、TT 四种组合：transpose_x1/transpose_a 表示转置左矩阵；transpose_x2/transpose_b 表示转置右矩阵。布尔别名冲突会报错，input_dict 与 extra_param 的冲突也会报错。hanguang 已有的 trans_a/trans_b 别名映射继续有效。

形状接口输入的是实际存储形状，转置后计算逻辑 M/K/N，并验证 K 和输出形状。旧 input_dict 的 m/k/n 仍表示乘法的逻辑维度。DSL 保留真实存储形状和相应搬运切片，将转置标志传给 MMAD；耗时模型根据标志解释 M/K/N，不通过相等维度猜测显式转置。

A5 的已有 BF16 专用模型仍保留其原先 transpose_x1=false、transpose_x2=true 等限制；本次只补齐原生别名转换，不将 A2/A3 算法冒充 A5 专用模型。

## MoeGatingTopK

第二输入为 biasOptional，shape 为 [专家数]。依据 ops-transformer/moe/moe_gating_top_k/docs/aclnnMoeGatingTopK.md 的公式，bias 加在归一化之后、专家选择之前；DSL 增加 bias 的 GM→UB 搬运、FP32 转换、广播和加法。形状入口支持一个或两个输入，input_dict 可使用 bias_shape/bias_dtype。

参考：https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/aolapi/context/ops-transformer/aclnnMoeGatingTopK.md

范围说明：A2/A3 仍是原有 sigmoid + TopK 的简化性能模型，保留单输出接口；TopK 耗时仍为已有占位实现，没有声称完整实现官方接口的分组筛选、renorm、索引输出或数值执行。A5 已有更完整的独立模型，本次不改写它。

## 验证

新增 tests/st/model_accuracy/test_native_input_extensions.py，覆盖四种转置及 MIR 标志、epsilon 属性/标量输入、bias 搬运与额外耗时、别名冲突和非法参数。hanguang 的 tests/st/test_tilesim_dsl.py 增加最外层 API 的两组转置名称和其他两类输入测试。

这些测试验证输入契约与仿真执行，不代表新增硬件精度标定。
