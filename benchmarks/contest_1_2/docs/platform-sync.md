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
git -C /root/ntops-c500/ninetoothed remote add personal \
  https://github.com/zhuyuxiaoxiao/ninetoothed.git
git -C /root/ntops-c500/ntops.lab remote add personal \
  https://github.com/zhuyuxiaoxiao/ntops.lab.git

git -C /root/ntops-c500/ninetoothed branch baseline/contest-1-2 4295e9c767805b619418f9ab8d0692f186772b1b
git -C /root/ntops-c500/ninetoothed branch platform/metax-c500 4295e9c767805b619418f9ab8d0692f186772b1b
git -C /root/ntops-c500/ntops.lab branch baseline/contest-1-2 17b1dbd602fbbc84f35a5d37849becf6d8d72532
git -C /root/ntops-c500/ntops.lab branch platform/metax-c500 17b1dbd602fbbc84f35a5d37849becf6d8d72532

git -C /root/ntops-c500/ninetoothed push --atomic -u personal baseline/contest-1-2 platform/metax-c500
git -C /root/ntops-c500/ntops.lab push --atomic -u personal baseline/contest-1-2 platform/metax-c500
```

已有 remote 或分支时先检查 URL/commit，跳过对应创建命令，不强制覆盖。
目前 C500 源码与 baseline 一致，因此初始 commit 相同是正常的。后续在确认
工作区干净后切换平台分支进行开发，只暂存明确修改，不用 `git add .`。

## Ascend 云端：提交真实调试状态

先确认本机 Git 作者身份为本人。未配置时，使用本人的姓名及 GitHub 邮箱
设置当前仓库的 `user.name`、`user.email`。下面在 Ascend 云端执行：

```bash
export NTOPS_WORK_ROOT=/root/work/filestorage/ntops-work
cd "$NTOPS_WORK_ROOT/ninetoothed-cann81-manual"
git status --short
git remote add personal https://github.com/zhuyuxiaoxiao/ninetoothed.git
git switch -c platform/ascend-910b2
git add -- src/ninetoothed/backends/emitters/ascendc.py
git diff --cached --stat
git commit -s -m "Record CANN 8.1 AscendC debugging checkpoint" \
  -m "WIP: SetAddr compiles; add and TPipe probe still fail with 507015. Empty-kernel checks finish but the process segfaults. Torch-only reference exits normally."
git push -u personal platform/ascend-910b2

cd "$NTOPS_WORK_ROOT/ntops.lab"
git remote add personal https://github.com/zhuyuxiaoxiao/ntops.lab.git
git branch platform/ascend-910b2 17b1dbd602fbbc84f35a5d37849becf6d8d72532
git push -u personal platform/ascend-910b2
```

已有 remote/分支时先核对后跳过创建；分支已存在则检查后切换现有分支。
当前唯一已报告的源码改动是 emitter，提交前若出现其他 staged 文件先检查。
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
