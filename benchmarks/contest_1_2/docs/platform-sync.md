# NVIDIA、Ascend 910B2 与 MetaX C500 源码同步

## 仓库和版本

保留 `origin` 指向官方，个人 Fork 使用 `personal`：

```text
https://github.com/zhuyuxiaoxiao/ninetoothed.git
https://github.com/zhuyuxiaoxiao/ntops.lab.git
```

两个仓库各使用 `baseline/contest-1-2`、`platform/nvidia-5070ti`、
`platform/ascend-910b2`、`platform/metax-c500`。Fork 默认主分支保持原状。

```text
ninetoothed baseline 4295e9c767805b619418f9ab8d0692f186772b1b
ntops.lab   baseline 17b1dbd602fbbc84f35a5d37849becf6d8d72532
```

每次测试记录两仓库的完整 commit、dirty/diff、环境和实际导入路径。同名分支
不保证配套。同步的是提交后的源码与配置说明，三种平台不共用虚拟环境目录。

- NVIDIA：1124 项清单正确性通过，无稳态耗时。本分支包含方案与历史数据。
- Ascend：SetAddr 修改编译通过，原 add 与 TPipe 对照仍报 507015；空内核同步
  完成后进程段错误，仅 TorchNPU 的参考进程退出码为 0。该分支应标为调试中。
- C500：两仓库 HEAD 等于 baseline，七个算子冒烟入口通过，无全量或性能结论。

## 本地 NVIDIA 电脑：首次推送

本机 SSH 配置已提供 `github-zhuyuxiaoxiao`，选择该账号的独立密钥。
本地两个 `personal` 地址使用这个别名，例如
`git@github-zhuyuxiaoxiao:zhuyuxiaoxiao/ninetoothed.git`。
若提示权限拒绝且账号是其他用户，先检查 SSH 身份；`git user.name` 只控制
提交作者，不决定 SSH 登录身份。可在本机执行：

```bash
ssh -T git@github-zhuyuxiaoxiao
```

欢迎信息应显示 `Hi zhuyuxiaoxiao!`。该检查成功时 GitHub 仍可能返回退出码 1，
以欢迎信息判断。这个 SSH 别名仅适用于已配置它的本机；云端仍按下面的实际
账号配置认证。

下面仅在本地电脑执行。当前初始 Ascend/MetaX 引用只包含对应 baseline；
Ascend 的云端改动必须由云端另行提交。NVIDIA 的 ntops.lab 分支包含本目录资料。

```bash
(
  set -e
  for NTOPS_SYNC_REPO in ninetoothed ntops.lab; do
    git -C "/data/ninetoothed/$NTOPS_SYNC_REPO" push --atomic -u personal \
      baseline/contest-1-2 platform/nvidia-5070ti \
      platform/ascend-910b2 platform/metax-c500
  done
)
```

普通 push 会拒绝非快进覆盖；有不同远端进展时先比对，不强推。各端需配置
本人的 GitHub 写权限。不能改用官方 origin 推送个人实验。
先完成本地首次推送、确认远端分支存在，再执行下面的云端同步。

## C500 云端：忽略生成目录

在 C500 终端初次执行一次。规则只写入该机器的 Git exclude，不改 baseline
的 tracked `.gitignore`，不删除任何文件：

```bash
(
  set -e
  cd /root/ntops-c500/ntops.lab
  NTOPS_C500_EXCLUDE="$(git rev-parse --git-path info/exclude)"
  printf '\n/.venv-c500/\n/.cache/\n/.c500-results/\n' >> "$NTOPS_C500_EXCLUDE"
  git status --short
)
```

随后在两个仓库新增个人 remote、创建并推送基线和 C500 引用：

```bash
(
  set -e
  stop() { printf '%s\n' "$*" >&2; exit 1; }
  for NTOPS_C500_NAME in ninetoothed ntops.lab; do
    NTOPS_C500_REPO="/root/ntops-c500/$NTOPS_C500_NAME"
    case "$NTOPS_C500_NAME" in
      ninetoothed) NTOPS_C500_BASE=4295e9c767805b619418f9ab8d0692f186772b1b ;;
      ntops.lab) NTOPS_C500_BASE=17b1dbd602fbbc84f35a5d37849becf6d8d72532 ;;
    esac
    test "$(git -C "$NTOPS_C500_REPO" rev-parse HEAD)" = "$NTOPS_C500_BASE" || stop "HEAD 已改变，保留现状后检查"
    test -z "$(git -C "$NTOPS_C500_REPO" status --porcelain)" || stop "工作区不干净，先检查"
    if ! git -C "$NTOPS_C500_REPO" remote get-url personal >/dev/null 2>&1; then
      git -C "$NTOPS_C500_REPO" remote add personal "https://github.com/zhuyuxiaoxiao/$NTOPS_C500_NAME.git"
    fi
    for NTOPS_C500_URL in "$(git -C "$NTOPS_C500_REPO" remote get-url personal)" "$(git -C "$NTOPS_C500_REPO" remote get-url --push personal)"; do
      case "$NTOPS_C500_URL" in
        "https://github.com/zhuyuxiaoxiao/$NTOPS_C500_NAME.git"|"git@github.com:zhuyuxiaoxiao/$NTOPS_C500_NAME.git") ;;
        *) stop "personal URL 不符，保留配置并停止" ;;
      esac
    done
    git -C "$NTOPS_C500_REPO" fetch personal
    for NTOPS_C500_BRANCH in baseline/contest-1-2 platform/metax-c500; do
      if git -C "$NTOPS_C500_REPO" show-ref --verify --quiet "refs/heads/$NTOPS_C500_BRANCH"; then
        test "$(git -C "$NTOPS_C500_REPO" rev-parse "refs/heads/$NTOPS_C500_BRANCH")" = "$NTOPS_C500_BASE" || stop "已有分支含其他进展，不覆盖"
      else
        git -C "$NTOPS_C500_REPO" branch "$NTOPS_C500_BRANCH" "$NTOPS_C500_BASE"
      fi
      if git -C "$NTOPS_C500_REPO" show-ref --verify --quiet "refs/remotes/personal/$NTOPS_C500_BRANCH"; then
        git -C "$NTOPS_C500_REPO" merge-base --is-ancestor "personal/$NTOPS_C500_BRANCH" "$NTOPS_C500_BRANCH" || stop "远端已有不同进展，不推送"
      fi
    done
    git -C "$NTOPS_C500_REPO" push --atomic -u personal baseline/contest-1-2 platform/metax-c500
  done
)
```

已有 remote 或分支会先核对后复用；有不同进展时停止，不覆盖或重置。
目前 C500 源码与 baseline 一致，因此初始 commit 相同是正常的。后续在确认
工作区干净后切换平台分支进行开发，只暂存明确修改，不用 `git add .`。

## Ascend 云端：提交真实调试状态

先确认本机 Git 作者身份为本人。未配置时，使用本人的姓名及 GitHub 邮箱
设置当前仓库的 `user.name`、`user.email`。下面在 Ascend 云端执行：

```bash
(
  set -e
  stop() { printf '%s\n' "$*" >&2; exit 1; }
  personal_remote() {
    if ! git remote get-url personal >/dev/null 2>&1; then
      git remote add personal "https://github.com/zhuyuxiaoxiao/$1.git"
    fi
    for NTOPS_ASCEND_URL in "$(git remote get-url personal)" "$(git remote get-url --push personal)"; do
      case "$NTOPS_ASCEND_URL" in
        "https://github.com/zhuyuxiaoxiao/$1.git"|"git@github.com:zhuyuxiaoxiao/$1.git") ;;
        *) stop "personal URL 不符，保留配置并停止" ;;
      esac
    done
    git fetch personal
  }
  platform_branch() {
    git merge-base --is-ancestor "$1" HEAD || stop "HEAD 不是指定 baseline 的后代"
    if git show-ref --verify --quiet refs/heads/platform/ascend-910b2; then
      test "$(git rev-parse platform/ascend-910b2)" = "$(git rev-parse HEAD)" || stop "同名分支与当前 HEAD 不同，保留 WIP 后检查"
      git switch platform/ascend-910b2
    else
      git switch -c platform/ascend-910b2
    fi
    test "$(git branch --show-current)" = platform/ascend-910b2 || stop "未处于目标分支"
    if git show-ref --verify --quiet refs/remotes/personal/platform/ascend-910b2; then
      git merge-base --is-ancestor personal/platform/ascend-910b2 HEAD || stop "远端有不同进展，保留 WIP 并停止"
    fi
  }
  only_emitter_staged() {
    NTOPS_ASCEND_STAGED="$(git diff --cached --name-only)"
    test -z "$NTOPS_ASCEND_STAGED" || test "$NTOPS_ASCEND_STAGED" = "$NTOPS_ASCEND_EMITTER" || stop "存在其他暂存文件，保留暂存区并停止"
  }
  NTOPS_WORK_ROOT=/root/work/filestorage/ntops-work
  NTOPS_ASCEND_EMITTER=src/ninetoothed/backends/emitters/ascendc.py
  cd "$NTOPS_WORK_ROOT/ninetoothed-cann81-manual"
  git status --short
  only_emitter_staged
  personal_remote ninetoothed
  platform_branch 4295e9c767805b619418f9ab8d0692f186772b1b
  git add -- "$NTOPS_ASCEND_EMITTER"
  only_emitter_staged
  git diff --cached --check
  git diff --cached --stat
  if ! git diff --cached --quiet; then
    git commit -s -m "Record CANN 8.1 AscendC debugging checkpoint" \
      -m "WIP: SetAddr compiles; add and TPipe probe still fail with 507015. Empty-kernel checks finish but the process segfaults. Torch-only reference exits normally."
  else
    test "$(git rev-parse HEAD)" != 4295e9c767805b619418f9ab8d0692f186772b1b || stop "没有可提交的调试修改"
  fi
  git push -u personal platform/ascend-910b2

  cd "$NTOPS_WORK_ROOT/ntops.lab"
  test "$(git rev-parse HEAD)" = 17b1dbd602fbbc84f35a5d37849becf6d8d72532 || stop "ntops.lab HEAD 已改变，先检查"
  test -z "$(git status --porcelain)" || stop "ntops.lab 工作区不干净，先检查"
  personal_remote ntops.lab
  platform_branch 17b1dbd602fbbc84f35a5d37849becf6d8d72532
  git push -u personal platform/ascend-910b2
)
```

同名本地分支须与当前 HEAD 相同才复用；远端须为当前 HEAD 的祖先，否则停止。
失败不会重置、删除或清空暂存区；保留现场后比较分支，不强推。
此提交是失败检查点，不代表适配完成。临时空内核探针不是正常算子实现。

## 后续同步与工具复用

修改端提交明确文件并 `git push personal <平台分支>`。另一端先
`git fetch personal`，在独立工作区查看真实 commit；工作区干净时才用
`git merge --ff-only personal/<平台分支>` 更新。已有未提交实验先保存。

云端代码不会自动出现在本地，本地实验也不会自动出现在云端。首次发布后，
可在云端为 `personal/platform/nvidia-5070ti` 建独立 ntops.lab 工具 worktree，
使用本目录 runner 对另外两个干净 baseline worktree 验证。MetaX 可选择
`--hardware metax`；Ascend 暂无该 runner 的 NPU 适配入口。

缓存、虚拟环境、生成的共享库、core dump 和大批原始日志不进入源码提交。
结果按平台和版本分别保存；任何成功输出还需结合整个进程退出码判断。
