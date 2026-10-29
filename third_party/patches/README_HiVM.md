# VFSim HiVM 接口补丁

## 历史配套版本：0.3.0+tilesim.hivm2

当前默认配套版本由 requirements-vfsim.txt 指定为 VFSim 0.4.0+tilesim.dc4278a，安装说明见 [VF 建模指南](../../docs/reference/vf_modeling_and_validation_guide.md)。不要将本目录的 0.3 补丁直接应用到 0.4。

以下保留旧版 HiVM 包的来源与重建步骤，供历史结果复现。复现旧版时安装：

```bash
python -m pip install --no-deps third_party/wheels/vfsimulator-0.3.0+tilesim.hivm2-py3-none-any.whl
```

共用环境推荐使用 `pip install --no-deps --target <独立目录>`，仅在本次进程的 `PYTHONPATH` 中加入该目录，避免替换其他用户使用的包。

## 来源与重建

基础包为仓库中的 `vfsimulator-0.3.0-py3-none-any.whl`，SHA256 为 `14566b8df87c9440039d5e708512a29428925b48fa58c0e0dd57c496ea872fe0`。补丁 `vfsimulator_0.3_hivm_support.patch` 的路径以解包目录为根。只修改 instruction catalog 和告警返回字段，不修改核心调度器、ISA 时序参数或芯片配置。

```bash
python third_party/patches/build_vfsim03_hivm.py
```

构建脚本校验基础包，应用补丁，更新版本及 RECORD，使用固定 ZIP 时间戳；产物 SHA256 应为 `d81f1dabf69deab1d1b7f896812ba672d592adf639492029bca5ab3612c00aae`。已验证重建与提交候选包逐字节一致。构建时统一 catalog 的 JSON 格式；源码补丁只保留实际语义变更，便于迁回 VFSim 源码。

## 补丁内容与边界

- 添加 PLT 的 predicate/count/remaining 操作数签名以及 b8/b16/b32 形式，使动态掩码及剩余元素计数依赖进入仿真。
- 补充 PSET 的 ALLF、VL3、M3、M4 模式。
- 补充 VINTLV/VDINTLV 的 16 位形式，供实际 attention HiVM 使用。
- 将 VFSim 参数缺失告警放入返回结果的 `raw.instruction_fallback_warnings`，由 TileSim 标记 approximation。

上述签名允许表达真实指令，但不代表有了经硬件校准的周期。缺失时序参数仍沿用 VFSim 原生缺省估值并保留告警。HiVM VLDSX2(mode=19) 到 VLDS(DINTLV_B32)、VLDAS/VLDUS 状态、PSTU/VSTAS 谓词存储及 Compare 展开的转换在 TileSim 中完成。

编译器依据：HIVMAVEAttrs.td 的 LoadDist/MaskPattern 定义，以及 HIVMAVEToAVEIntrin.cpp 的 DINTLV_B32 降级路径。仅确认的 FP32、mode=19、零额外偏移且不启用 post-update 的 VLDSX2 形式走此映射，未知模式显式报错。

## 文件保留范围

历史 HiVM 校准使用 `0.3.0+tilesim.hivm2` 配套包。原版 `0.3.0` wheel 是重建输入，补丁和构建脚本用于审查及复现，因此同时保留；它们不是需要同时安装的两个运行时。当前运行环境应使用 requirements-vfsim.txt 指定的版本，无需同时安装历史包。

## 验证

HiVM 接口、谓词链、状态与地址语义测试位于 `tests/ut/core/frontend/adaptor/hivm/`；Compare/CompareScalar 的 FP16、FP32 真实 VFSim 执行验证位于 `tests/ut/core/backend/tile_op_costmodel/test_a5_predicate_calibration.py`。包括未知双寄存器加载模式拒绝、链式 VLDUS alignment state、PSTU 打包字节量与指针增量等检查。
