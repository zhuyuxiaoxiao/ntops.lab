# NVIDIA baseline 正确性验证记录

本轮清单中的 **1124/1124 个条目全部通过**链接的原始 `spec.check()`，且每项实际配置均匹配清单。失败、超时、OOM、配置未验证条目均为 **0**。

已交叉核对 `plan.json`、`results.csv` 和 `cases/*/latest.json`：编号均唯一且完整覆盖 `NTOPS-0001` 至 `NTOPS-1124`；算子名、分类、形状、dtype、参数、验证脚本链接一致。1124 份逐项日志存在，每项退出码均为 0。本轮共有 1124 次尝试。

## 运行环境

| 项目 | 记录 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU，计算能力 12.0 |
| NVIDIA 驱动 | 580.178.04 |
| Python | 3.11.18，`ntops-dev` |
| PyTorch / CUDA runtime | 2.14.1+cu130 / 13.0 |
| Triton / NumPy | 3.8.0 / 2.4.6 |
| ntops.lab | `17b1dbd602fbbc84f35a5d37849becf6d8d72532` |
| NineToothed | `4295e9c767805b619418f9ab8d0692f186772b1b` |
| 随机种子 / 逐项进程超时 | 20260917 / 300 秒 |
| 执行时间 | 2026-12-25 21:30:13 至 22:29:34（UTC+8） |

运行记录中的两个源码工作树均为 clean。依赖完整快照见 [requirements.txt](requirements.txt)，硬件快照见 [hardware.json](hardware.json)，代码与环境指纹见 [run_metadata.json](run_metadata.json)。

## 分类结果

| 类别 | 通过 / 总数 |
|---|---:|
| pointwise | 457 / 457 |
| fused/general | 283 / 283 |
| reduction | 177 / 177 |
| linear | 98 / 98 |
| layout | 91 / 91 |
| creation | 11 / 11 |
| normalization | 6 / 6 |
| fused/fla | 1 / 1 |
| 合计 | **1124 / 1124** |

## 数据来源与解释边界

清单来源为 `赛题1-2-算子测试清单.xlsx`，SHA256 为 `5dee9945f48a8ff79c36665ff7edf00fba7ab96bc9785e811da56d4b503eb550`。本轮 plan SHA256 与运行指纹一致。

- 这是清单链接的 baseline 正确性验证；保留各脚本原有容差和额外形状回归，不代表完整 PyTorch API、原地更新或 out 参数语义均已验证。
- **本轮未测稳态算子耗时，没有性能加速比或比赛性能得分。** 进程/校验墙钟时间包括导入、编译等开销，不能换算成算子延迟。
- 观测到最大的 PyTorch allocator allocated 峰值约 56.001 MiB、reserved 峰值 62 MiB，均来自 `layer_norm`。它们不包含全部设备内存开销，不能当作最低显存要求。
- worker 本进程的最大 RSS 约 1705.27 MiB，来自 `max_unpool3d`；不包含编译子进程的总内存。
- 是否可作为正式参赛结果，还需符合主办方硬件、依赖与正式评测要求。

逐项结果见 [results.csv](results.csv)，汇总见 [summary.json](summary.json)，原始日志与配置观测位于 `cases/NTOPS-xxxx/`。
