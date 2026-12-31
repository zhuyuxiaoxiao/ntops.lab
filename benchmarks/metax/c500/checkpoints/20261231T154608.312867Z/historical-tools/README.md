# 沐曦 C500 全量验证与优化流程

## 已有证据与本轮范围

用户云端镜像为 Ubuntu 24.04 x86_64，Python 3.12.11，
MACA 3.8.4.9，驱动 3.9.35，PyTorch `2.10.0+metax3.8.4.1`，
Triton 3.6.0，NumPy 1.26.4，SymPy 1.14.0。
设备为单张 MetaX C500，64 GiB 显存；实际 Triton 目标为
`GPUTarget(backend='maca', arch=80, warp_size=64)`。

根据用户提供的云端日志，以下原始规格已通过：
`add`、`relu`、`sum`、`softmax`、`rms_norm`、`layer_norm`、`mm`。
这不是 C500 全量结果，也没有给出稳定调用时延。

本地 5070 Ti baseline 的 `summary.json` 记录 1124/1124 passed，
1124 项配置匹配。使用的源代码提交为：

- NineToothed: `4295e9c767805b619418f9ab8d0692f186772b1b`
- ntops.lab: `17b1dbd602fbbc84f35a5d37849becf6d8d72532`

云端保持这两个提交，先运行完全相同的测试清单、输入配置和原始容差。
本工具额外观测 `make_inputs` 和输出元数据，区分数值通过与清单配置匹配。
种子默认 20260917，单算子进程上限默认 300 秒，包含导入、编译、调优和检查；
这是开发超时保护，不是性能分数或赛事执行时限。

## 工具包与目录

`c500-validation-kit.tar.gz` 来自当前工作区的 `evaluation/` 工具，
不在两个官方源码仓库中，需要单独上传到云端 `~/ntops-c500/`。
两个项目的源码仍使用云端已经克隆的官方仓库。

工具包包含独立进程验证器、输入核对器、原始 1124 项计划与 xlsx、
C500 启动脚本、对比工具，以及本地 5070 已有结果的三个小文件。
不包含 5070 编译缓存、CUDA 安装包或 Python 虚拟环境。

```text
~/ntops-c500/
  ninetoothed/
  ntops.lab/                 # 内含已配置的 .venv-c500
  c500-validation/           # 工具包解压目录
  results/                   # 与两个源码仓库分离
```

工具通过 `mx-smi`（或 `mc-smi`）采集设备信息，并检查 Triton 实际后端为 MACA。
SMI 输出中的时间、使用率等动态值只归档，不参与断点续跑的环境指纹。

## 开始全量验证

先在云端解压并激活已有环境：

```bash
cd ~/ntops-c500
tar -xzf c500-validation-kit.tar.gz
cd ntops.lab
source .venv-c500/bin/activate
```

验证器要求原始源码干净。之前生成的 `.venv-c500/`、`.cache/`、
`.c500-results/` 不在当前仓库默认忽略规则中，可仅在本机排除：

```bash
printf '\n/.venv-c500/\n/.cache/\n/.c500-results/\n' >> .git/info/exclude
git status --short
git -C ../ninetoothed status --short
```

这两条 status 应无输出。源码本身若有修改，先保存修改并确定当前要测的是
原始基线还是适配版本；本工具的 baseline 模式只接受上述两个固定提交。

先跑移植工具自身的预检，再用少量算子确认输入观测逻辑：

```bash
bash ../c500-validation/run_c500_validation.sh --preflight-only

bash ../c500-validation/run_c500_validation.sh \
  --operators add,sum,softmax,rms_norm,mm,eye \
  --output "$HOME/ntops-c500/results/c500-tool-smoke"
```

之后全量运行（前台）：

```bash
bash ../c500-validation/run_c500_validation.sh
```

或在同一个已激活环境的终端后台运行，退出终端后继续：

```bash
mkdir -p ../results/c500-baseline
nohup bash ../c500-validation/run_c500_validation.sh \
  > ../results/c500-baseline/console.log 2>&1 &
```

同时只运行一个 GPU 验证任务。每个算子拥有独立进程，避免设备异常污染后续例；
控制器处理超时、中断和编译子进程清理，逐例持久化结果。

查看进度：

```bash
tail -f ../results/c500-baseline/console.log
cat ../results/c500-baseline/summary.json
```

前台 Ctrl+C 后，原命令可续跑；已经完成的失败默认保留。
同一源码、环境和超时设置下，主动重试失败项：

```bash
bash ../c500-validation/run_c500_validation.sh --retry-failed
```

改变超时（例如 `--timeout 600`）、筛选列表、依赖或代码时使用新的
`--output`；控制器会拒绝将不同环境混入已有结果。
默认超时下的 `timeout` 是待分析项，不代表该算子数值错误。

主要产物为 `results.csv`、`summary.json`、`run_metadata.json`、
`cases/NTOPS-xxxx/latest.json` 和每次尝试的日志。
`passed` 表示原始检查通过且至少一组配置匹配清单；
`passed_config_unverified` 仍需分析，不能计入严格 passed。
输出结构、参考失败、导入/编译/执行异常、OOM、超时和崩溃分别记录。

## 与 5070 已有结果比较

工具包包含本地结果的 `baseline_5070/` 摘要，可在全量进行中或完成后比较：

```bash
python ../c500-validation/compare_validation.py \
  --baseline ../c500-validation/baseline_5070 \
  --candidate ../results/c500-baseline \
  --output ../results/compare-5070-c500
```

对比按 case ID、算子和清单配置对齐，检查计划哈希与源码提交；
未运行项目单列 pending/missing，不当成失败。软件栈差异保存在对比元数据中。
5070 使用的 torch/Triton 版本与 C500 不同，结果说明跨栈正确性，
不把两个 runner 的进程总耗时相除得到算子加速比。

## 算子适配步骤

1. 完成原始 1124 项扫描，保存按类别、错误类型的汇总与失败日志。
2. 对一个失败例固定种子复现，拆出输入构造、NineToothed 执行、PyTorch 参考、
   数值比较阶段。确认是否为厂商参考算子不支持，而不是一律归咎于编译器。
3. 用最小输入区分修复层：包装与语义、算子表达式、平台配置、SSA/pass、
   Triton 源码生成，或厂商 Triton 后端。通用能力在编译器层修复，
   特定算子合同在对应包装/实现层修复。
4. 保持原始容差，新增必要回归。现有 mm 规格只有 FP16 32x32，
   atol=rtol=0.1；仅通过它不足以证明完整矩阵乘精度。
   追加尾块尺寸、长归约、非连续输入、支持的 dtype、极值以及 in-place/out 别名语义。
5. 用独立分支和提交记录修改；先失败例与边界，再相关类别，最后 C500 全量与
   5070 回归。通用 pass/emitter 还要运行相应编译器 CPU/后端测试。

当前 baseline 工具故意锁定源提交；适配提交的实验运行需显式记录新修订，
使用独立实验目录/验证配置。原始 baseline 记录保持不变。
默认 manifest 的 done 代表已有实现，不代表在每种硬件上已验证。

## 编译器优化步骤

先测量 C500 上修改前的性能，再用相同协议比较修改后版本：

1. 明确 kernel-only 或包装器端到端口径；编译/调优完成后预热和同步，
   固定输入、内存分配和原地算子重置方式。分别记录冷编译时间、稳定调用时延、
   显存与实际计时方法，避免异步提交时间混入结果。
2. 按逐算子耗时找热点，再使用厂商 mcTracer/mcProfiler 分析启动、访存、
   计算和资源限制。先排查 block、num_warps、num_stages、tile 等配置。
3. 现有源码没有 metax-c500 profile。先保持 generic 完成基线；
   新建独立 C500 profile 时只加入实测限制，不照搬 C550 参数。
   设备兼容接口 (8,0) 不是 NVIDIA SM80 架构能力证据；以实际 MACA/warp64 为准。
4. pointwise 关注访存/启动；reduction 关注 warp64、分组、尾块和累加；
   GEMM 关注 tile、共享内存与低精度累加；layout 关注 stride 与访存；
   fusion 优先形成 SSA 上可泛化的规则，而不是按算子名写特例。
5. 每次只改变一项可解释策略，保存源提交、pass/config、生成源码、
   正确性和性能数据。比较 C500 修改前后的分布与退化情况，再做跨平台回归。

现有 `compiler/benchmark.py` 有 graph、device event 和同步 Python 计时回退。
做公开性能对比时还应记录实际使用的方法；同一个毫秒返回值不能说明计时协议相同。
每轮分别设置 `NINETOOTHED_CACHE_DIR` 和 `TRITON_CACHE_DIR`，
避免混用两种硬件或不同优化版本的调优选择。

官方参考：

- https://developer.metax-tech.com/api/client/document/preview/367/C500_mcTritonUserGuide_CN.html
- https://developer.metax-tech.com/api/client/document/preview/479/C500_mcTracerManual_CN.html
- https://developer.metax-tech.com/api/client/document/preview/1121/split_files/概述.html
