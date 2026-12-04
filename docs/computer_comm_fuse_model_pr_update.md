> 本文为先前版本历史记录；当前整改版的基线、接口限制和实际测试结果见 [合入整改报告](computer_comm_fuse_model_review_hardening.md)。

# PR 更新说明：统一通算融合模型命名

## PR 标题

统一通算融合模型命名为 Computer-Comm-Fuse-Model

## PR 描述

### 背景

本次在原有通算融合算子在线查询能力基础上，统一模型在 TileSim 内的产品命名、Python 包结构、模型文件、API 参数、CLI、测试及文档标识。

### 修改内容

- 将模型模块统一为 `ops.theo.common.computer_comm_fuse_model`。
- 将模型类、加载函数、特征生成器和模型文件改为不带内部迭代版本号的正式命名。
- 将请求字段统一为 `input_dict.computer_comm_fuse_model.case`。
- 将预测目标字段统一为 `extra_param.computer_comm_fuse_model_latency_target`。
- 将响应元数据统一为 `tiling_info.computer_comm_fuse_model`。
- 更新四个 V2/V3 Dispatch/Combine THEO 注册入口。
- 更新 CLI、示例、README、中文使用说明、模型设计文档及测试报告。
- 保留模型文件完整性校验，并重新计算模型、Schema、Runtime、训练支持文件哈希。
- 保持 Stage 1 / Stage 2 拟合系数载荷及预测公式不变。

### 验证结果

- Computer-Comm-Fuse-Model Case Query + CLI：31 passed。
- `tests/ut/ops/theo`：33 passed。
- 九个新 Case 使用重命名后的 CLI 查询：9/9 PASS。
- Wheel 构建：PASS；确认 wheel 包含重命名后的模型模块、JSON 模型文件及来源证据。
- Stage 1 + Stage 2 系数载荷 SHA256 保持不变。
- 本次不宣称 Native DSL/MIR/VF 特征等价认证完成，也不宣称新增 Case 已完成真机精度验证。

### 接口迁移提示

这是合并前的正式命名调整。调用方应使用新的请求字段和返回元数据路径；不保留旧命名的兼容别名，以避免产品内同时存在两套接口名称。

原始来源发布证据保存在 `provenance/original_model_release/`，仅用于审计和来源追溯，不属于当前模块/API/CLI 命名。

---

## PowerShell：应用 Patch、测试并更新现有 PR

将交付的 `TileSim_Computer_Comm_Fuse_Model_Naming_Refactor.patch` 下载到：

`$env:USERPROFILE\Downloads\TileSim_Computer_Comm_Fuse_Model_Naming_Refactor.patch`

然后在现有本地仓库根目录执行以下命令。此流程不创建新分支、不创建新 PR，也不覆盖远端历史。

```powershell
& {
    $ErrorActionPreference = "Stop"

    $Repo = "C:\Users\admin\src\tilesim-rc6-case-query"
    $Branch = "feat/rc6-fusion-case-query"
    $ExpectedBase = "ee5f068e5652bcd25a54cefc375f9ddebc258321"
    $Patch = Join-Path $env:USERPROFILE "Downloads\TileSim_Computer_Comm_Fuse_Model_Naming_Refactor.patch"
    $CommitMessage = "refactor: rename fusion model to computer-comm-fuse-model"

    Set-Location $Repo

    # 1. Verify the exact branch/base and a clean worktree.
    if ((git branch --show-current).Trim() -ne $Branch) {
        throw "WRONG BRANCH"
    }

    $Head = (git rev-parse HEAD).Trim()
    if ($Head -ne $ExpectedBase) {
        throw "UNEXPECTED BASE COMMIT: $Head"
    }

    if (@(git status --porcelain).Count -ne 0) {
        git status --short
        throw "WORKTREE MUST BE CLEAN BEFORE PATCH"
    }

    if (!(Test-Path -LiteralPath $Patch)) {
        throw "PATCH FILE NOT FOUND: $Patch"
    }

    # 2. Check and apply the patch.
    git apply --check $Patch
    if ($LASTEXITCODE -ne 0) {
        throw "PATCH APPLY CHECK FAILED"
    }

    git apply $Patch
    if ($LASTEXITCODE -ne 0) {
        throw "PATCH APPLY FAILED"
    }

    # 3. Run the model query tests.
    $env:PYTHONPATH = "."
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:OMP_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"

    python -m pytest -q `
        tests/ut/ops/theo/test_computer_comm_fuse_model.py `
        tests/ut/ops/theo/test_computer_comm_fuse_model_cli.py

    if ($LASTEXITCODE -ne 0) {
        throw "MODEL QUERY TESTS FAILED"
    }

    # 4. Run the full THEO regression directory.
    python -m pytest -q tests/ut/ops/theo --tb=short

    if ($LASTEXITCODE -ne 0) {
        throw "THEO REGRESSION FAILED"
    }

    # 5. Build the wheel offline. No dependency download.
    $WheelDir = Join-Path $env:TEMP "tilesim-computer-comm-fuse-model-wheel"
    New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null

    python -m pip wheel . --no-deps --no-build-isolation -w $WheelDir

    if ($LASTEXITCODE -ne 0) {
        throw "WHEEL BUILD FAILED"
    }

    # Restore pre-existing tracked build snapshots modified by wheel generation.
    git restore --worktree -- build/lib tilesim.egg-info

    if ($LASTEXITCODE -ne 0) {
        throw "BUILD SNAPSHOT RESTORE FAILED"
    }

    # 6. Review the patch and stage all intentional source changes.
    git diff --check
    if ($LASTEXITCODE -ne 0) {
        throw "GIT DIFF CHECK FAILED"
    }

    git status --short
    git diff --stat

    git add -A

    git diff --cached --check
    if ($LASTEXITCODE -ne 0) {
        throw "STAGED DIFF CHECK FAILED"
    }

    # 7. Commit.
    git commit -m $CommitMessage
    if ($LASTEXITCODE -ne 0) {
        throw "COMMIT FAILED"
    }

    $LocalHead = (git rev-parse HEAD).Trim()

    # 8. Push the same commit to private repository and existing public fork.
    foreach ($Remote in @("origin", "pr-fork")) {
        git push $Remote "HEAD:refs/heads/$Branch"
        if ($LASTEXITCODE -ne 0) {
            throw "PUSH FAILED: $Remote"
        }

        $RemoteResult = @(git ls-remote $Remote "refs/heads/$Branch")
        if ($LASTEXITCODE -ne 0 -or $RemoteResult.Count -eq 0) {
            throw "REMOTE VERIFY FAILED: $Remote"
        }

        $RemoteSHA = ($RemoteResult[0] -split "\s+")[0]
        if ($RemoteSHA -ne $LocalHead) {
            throw "REMOTE SHA MISMATCH: $Remote"
        }

        Write-Host "$Remote=PUSH_PASS SHA=$RemoteSHA"
    }

    if (@(git status --porcelain).Count -ne 0) {
        git status --short
        throw "WORKTREE NOT CLEAN AFTER PUSH"
    }

    Write-Host "COMMIT=$LocalHead"
    Write-Host "PRIVATE_REPOSITORY=SYNCED"
    Write-Host "PUBLIC_FORK=SYNCED"
    Write-Host "EXISTING_PR_UPDATED=YES"
    Write-Host "FINAL_STATUS=CLEAN"
}
```

现有 PR 会因为公开 Fork 上同名分支更新而自动更新。不要重新创建 PR。
