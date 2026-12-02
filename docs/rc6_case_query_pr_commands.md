# RC6 Case Query 1.0.0 — 私仓优先与 PR 执行流程（PowerShell）

本流程遵守仓库 `AGENTS.md`：官方上游为 `tilesim/tilesim`，PR base 为其默认开发分支（当前仓库规范写为 `master`），个人工作仓作为 `origin`，官方仓作为 `upstream`。先准备个人私有工作仓，再推送功能分支并提 PR。

> GitHub 的 fork 可见性继承上游：私有仓库的 fork 为私有；公开仓库的 fork 为公开，不能把公开仓库的 fork 单独改成 private。因此脚本先读取上游 `isPrivate`：上游私有时创建私有 fork；上游公开时先创建独立 private mirror，再创建公开 fork 作为 PR head。公开上游的 PR 分支和提交会公开可见，推送前请确认 RC6 模型文件与参数允许公开。

## 0. 准备文件

下载并放到本机：

- `TileSim_RC6_Case_Query_1.0.0.patch`
- `TileSim_RC6_Case_Query_Validation_Evidence.zip`

确认已安装 Git、GitHub CLI (`gh`) 和 Python 3.13；GitHub CLI 必须已登录并有 `tilesim/tilesim` 的读取/提 PR 权限。

## 1. 创建/准备私有仓库，再准备 PR fork

下面命令会自动读取当前 GitHub 登录用户，不需要手工写用户名。默认工作目录为 `$HOME\src\tilesim-rc6-case-query`。

```powershell
$ErrorActionPreference = "Stop"

$Upstream = "tilesim/tilesim"
$Branch = "feat/rc6-fusion-case-query"
$Patch = "$HOME\Downloads\TileSim_RC6_Case_Query_1.0.0.patch"
$EvidenceZip = "$HOME\Downloads\TileSim_RC6_Case_Query_Validation_Evidence.zip"
$WorkRoot = "$HOME\src"
$Repo = Join-Path $WorkRoot "tilesim-rc6-case-query"
$SnapshotCommit = "449c220340cce5ccc71cab13932764225c9db47f"

if (!(Test-Path $Patch)) { throw "Patch not found: $Patch" }
if (!(Test-Path $EvidenceZip)) { throw "Validation evidence ZIP not found: $EvidenceZip" }
if (Test-Path $Repo) { throw "Work directory already exists: $Repo. Use a new clean directory; do not overwrite existing work." }
New-Item -ItemType Directory -Force -Path $WorkRoot | Out-Null

gh auth status
gh auth setup-git
$Owner = (gh api user --jq .login).Trim()
$UpstreamMeta = gh repo view $Upstream --json nameWithOwner,isPrivate,defaultBranchRef | ConvertFrom-Json
$Base = $UpstreamMeta.defaultBranchRef.name
if ([string]::IsNullOrWhiteSpace($Base)) { throw "Cannot resolve upstream default branch" }

if ($UpstreamMeta.isPrivate) {
    # Private upstream -> GitHub creates a private fork. This is the intended AGENTS.md path.
    $ForkRepo = "$Owner/tilesim"
    $ForkView = gh repo view $ForkRepo --json nameWithOwner,isPrivate,isFork,parent 2>$null
    if ($LASTEXITCODE -ne 0) {
        gh repo fork $Upstream --fork-name tilesim --clone=false --remote=false
        if ($LASTEXITCODE -ne 0) { throw "Could not create the personal fork of $Upstream" }
        $ForkView = gh repo view $ForkRepo --json nameWithOwner,isPrivate,isFork,parent | ConvertFrom-Json
    } else {
        $ForkView = $ForkView | ConvertFrom-Json
    }
    if (!$ForkView.isFork -or !$ForkView.isPrivate -or $ForkView.parent.nameWithOwner -ne $Upstream) {
        throw "Expected $ForkRepo to be a private fork of $Upstream; refusing to push."
    }
    gh repo clone $ForkRepo $Repo
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone private fork $ForkRepo" }
    Set-Location $Repo
    if ((git remote) -contains "upstream") {
        git remote set-url upstream "https://github.com/tilesim/tilesim.git"
    } else {
        git remote add upstream "https://github.com/tilesim/tilesim.git"
    }
    $PrRemote = "origin"
    $PrHeadOwner = $Owner
} else {
    # Public upstream -> private fork is impossible on GitHub. First create a private mirror,
    # then create/use the public fork only as the PR source branch.
    git clone "https://github.com/tilesim/tilesim.git" $Repo
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone $Upstream" }
    Set-Location $Repo
    git remote rename origin upstream

    $PrivateRepo = "$Owner/tilesim-rc6-case-query-private"
    $PrivateView = gh repo view $PrivateRepo --json nameWithOwner,isPrivate 2>$null
    if ($LASTEXITCODE -ne 0) {
        gh repo create $PrivateRepo --private --source . --remote origin --push --description "Private working mirror for TileSim RC6 Fusion Case Query"
        if ($LASTEXITCODE -ne 0) { throw "Failed to create private mirror $PrivateRepo" }
    } else {
        $PrivateView = $PrivateView | ConvertFrom-Json
        if (!$PrivateView.isPrivate) { throw "$PrivateRepo exists but is not private" }
        git remote add origin "https://github.com/$PrivateRepo.git"
        git push -u origin HEAD
    }

    $ForkRepo = "$Owner/tilesim"
    $ForkView = gh repo view $ForkRepo --json nameWithOwner,isPrivate,isFork,parent 2>$null
    if ($LASTEXITCODE -ne 0) {
        gh repo fork $Upstream --fork-name tilesim --clone=false --remote=false
        if ($LASTEXITCODE -ne 0) { throw "Could not create the public PR fork of $Upstream" }
        $ForkView = gh repo view $ForkRepo --json nameWithOwner,isPrivate,isFork,parent | ConvertFrom-Json
    } else {
        $ForkView = $ForkView | ConvertFrom-Json
    }
    if (!$ForkView.isFork -or $ForkView.parent.nameWithOwner -ne $Upstream -or $ForkView.isPrivate) {
        throw "Expected $ForkRepo to be a public fork of public upstream $Upstream; refusing to push."
    }
    git remote add pr-fork "https://github.com/$ForkRepo.git"
    $PrRemote = "pr-fork"
    $PrHeadOwner = $Owner
}

# Check that remotes are what we expect before applying anything.
git remote -v
if ((git remote get-url upstream) -notmatch "github.com[:/]tilesim/tilesim(\.git)?$") {
    throw "upstream remote is not the official tilesim/tilesim repository"
}

# Fetch the target branch and require the uploaded snapshot commit to exist in its history.
git fetch upstream $Base
if ($LASTEXITCODE -ne 0) { throw "Failed to fetch upstream/$Base" }
git cat-file -e "$SnapshotCommit^{commit}" 2>$null
if ($LASTEXITCODE -ne 0) { throw "Uploaded source snapshot commit is not present in local upstream history; stop and rebase/rebuild the patch against current upstream." }
git merge-base --is-ancestor $SnapshotCommit "upstream/$Base"
if ($LASTEXITCODE -ne 0) { throw "Snapshot commit is not an ancestor of upstream/$Base; do not apply this patch to an unrelated base." }

# Create a fresh feature branch from current upstream, not from a stale private default branch.
git switch -c $Branch "upstream/$Base"
if ($LASTEXITCODE -ne 0) { throw "Could not create feature branch $Branch" }

# Apply the content patch only after verifying the exact baseline ancestry.
git apply --check $Patch
if ($LASTEXITCODE -ne 0) { throw "Patch does not apply cleanly. Stop; do not use --reject or force." }
git apply $Patch
if ($LASTEXITCODE -ne 0) { throw "Patch application failed" }
git diff --check
if ($LASTEXITCODE -ne 0) { throw "git diff --check failed" }
```

## 2. 运行软件测试

不联网安装依赖。若本地环境尚未安装 VFSim，使用仓库内 wheel 安装到临时目录：

```powershell
$VfSimTarget = Join-Path $env:TEMP "tilesim-vfsim-0.5.0"
if (Test-Path $VfSimTarget) { Remove-Item -Recurse -Force $VfSimTarget }
python -m pip install --no-deps --no-index --target $VfSimTarget .\third_party\wheels\vfsimulator-0.5.0-py3-none-any.whl
if ($LASTEXITCODE -ne 0) { throw "Offline VFSim wheel installation failed" }

$env:PYTHONPATH = "$VfSimTarget;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

# RC6 and THEO focused regression: expected 27 passed.
python -m pytest -q tests/ut/ops/theo --tb=short
if ($LASTEXITCODE -ne 0) { throw "THEO focused tests failed" }

# Extract the separately delivered source-formula/278-case evidence bundle.
$EvidenceExtract = Join-Path $env:TEMP "tilesim-rc6-validation-evidence"
if (Test-Path $EvidenceExtract) { Remove-Item -Recurse -Force $EvidenceExtract }
Expand-Archive -LiteralPath $EvidenceZip -DestinationPath $EvidenceExtract
$Evidence = Join-Path $EvidenceExtract "TileSim_RC6_Case_Query_Validation_Evidence\validation\rc6_l2_feature_generator_20261202"

python $Evidence\replay.py `
  --fit-rc4 $Evidence\input_snapshot\fit_rc4_source_snapshot.txt `
  --metadata-header $Evidence\input_snapshot\input_metadata_header.tsv `
  --metadata-no-header $Evidence\input_snapshot\v3_input_metadata_no_header.tsv `
  --output $Evidence\replay_278_cases.json `
  --predictions-csv $Evidence\predictions_278_cases.csv
if ($LASTEXITCODE -ne 0) { throw "278-case source-formula replay failed" }

python $Evidence\verify_case_adapter_278.py `
  --repo-root $Repo `
  --output $Evidence\case_adapter_278_parity.json
if ($LASTEXITCODE -ne 0) { throw "278-case Case Adapter parity failed" }

python scripts/query_rc6_case.py `
  --op MoeDistributeDispatchV3 `
  --case-json examples/rc6_case_query/new_v3_dispatch_ep2_b48.json `
  --target critical --summary-only `
  --output $Evidence\new_case_cli_result.json
if ($LASTEXITCODE -ne 0) { throw "New Case CLI query failed" }
```

## 3. 提交到私仓并创建 PR

```powershell
# Confirm the actual push destinations before any push.
git remote -v
$OriginPushUrl = (git remote get-url --push origin).Trim()
Write-Host "PRIVATE_ORIGIN_PUSH_URL=$OriginPushUrl"
if ($OriginPushUrl -notmatch "github.com[:/].+/(tilesim|tilesim-rc6-case-query-private)(\.git)?$") {
    throw "origin push URL is not the expected personal private repository"
}
if ($PrRemote -eq "pr-fork") {
    $PrPushUrl = (git remote get-url --push pr-fork).Trim()
    Write-Host "PUBLIC_PR_FORK_PUSH_URL=$PrPushUrl"
}
git status --short

if ($PrRemote -eq "origin") {
    # Private upstream: origin is the private personal fork; push the PR branch there.
    git push -u origin $Branch
    if ($LASTEXITCODE -ne 0) { throw "Push to private fork failed" }
} else {
    # Public upstream: keep a private backup branch and also publish the PR branch to public fork.
    git push -u origin $Branch
    if ($LASTEXITCODE -ne 0) { throw "Push to private mirror failed" }
    git push -u pr-fork $Branch
    if ($LASTEXITCODE -ne 0) { throw "Push to public PR fork failed" }
}

# Create PR against the official upstream. The head must be the fork owner/branch.
gh pr create `
  --repo tilesim/tilesim `
  --base $Base `
  --head "$PrHeadOwner`:$Branch" `
  --title "feat: add RC6 Fusion Case online query to TileSim" `
  --body-file docs/rc6_case_query_pr_body.md
if ($LASTEXITCODE -ne 0) { throw "PR creation failed; branch is pushed, create PR manually using the same head/base." }
```

## 4. 基线或 Patch 不匹配时

如果 `SnapshotCommit` 不在当前 `upstream/$Base` 历史中，或 `git apply --check` 失败：

- 不要使用 `git apply --reject`；
- 不要强制覆盖当前仓库；
- 先根据目标 `upstream/$Base` 重新做一次三方对齐，再生成新的 patch 和回归结果；
- 不能把基于旧源码快照的测试结果冒充当前 upstream HEAD 的测试结果。

## 5. GitHub 可见性说明

GitHub 规定 fork 可见性继承 upstream：私有 upstream 的 fork 为私有；公开 upstream 的 fork 为公开。若 upstream 是公开仓库，private mirror 仅用于内部保存和工作，PR head 必须来自公开 fork，相关变更会公开显示。官方说明：

- https://docs.github.com/en/pull-requests/reference/forks
- https://cli.github.com/manual/gh_repo_fork
- https://cli.github.com/manual/gh_repo_create
