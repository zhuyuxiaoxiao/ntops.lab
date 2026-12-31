# 算子测点清单核验

- 原文件：`/home/yulinlin/snap/firefox/common/赛题1-2-算子测试清单.xlsx`
- SHA256：`5dee9945f48a8ff79c36665ff7edf00fba7ab96bc9785e811da56d4b503eb550`
- 工作表：平台汇总, 算子清单
- 测点表头位于 `算子清单` 的第 6 行。
- 共 1124 个测点、1124 个唯一算子，与 manifest 一一匹配。
- 全部验证脚本链接指定 ntops.lab `17b1dbd602fbbc84f35a5d37849becf6d8d72532`，且本地文件存在。
- 平台字段全部为“六平台”；表格没有指定具体硬件型号。

| 类别 | 测点数 |
|---|---:|
| creation | 11 |
| fused/fla | 1 |
| fused/general | 283 |
| layout | 91 |
| linear | 98 |
| normalization | 6 |
| pointwise | 457 |
| reduction | 177 |

## 配置与执行边界

输入形状原文 96 种，dtype 原文 7 种，布局及参数原文 33 种。
`plan.json` 保留每条原文、源行号和单元格，并提供解析后的输入 tensor 形状与 dtype；非 tensor 参数保留在参数原文中，不当作 tensor 输入。
声明输入张量的最大字节数为 12,582,912（12.00 MiB）。这只是表内输入的静态统计，不包括输出、参考结果、临时张量、工作区、运行时和编译器内存，不能当作峰值显存要求。
此工作簿没有给出正式计时预热次数、测量次数、同步与统计规则，也没有独立误差阈值表。执行应以链接的验证脚本为依据，并记录实际生成的输入元信息后核对表格，不能仅按算子名字运行而忽略配置。

## 代表测点

| 编号 | 算子 | 输入形状 | dtype | 参数 |
|---|---|---|---|---|
| NTOPS-0001 | affine_grid | (4, 2, 3) | float32 | 连续；size=(16, 16)，参数2=(4, 3, 16, 16)；参考参数 align_corners=False |
| NTOPS-0002 | eye | 无输入张量（输出 512 × 512） | float32 | 连续输出，n=512 |
| NTOPS-0214 | multi_head_attention_forward | #1 (128, 1, 64)；#2 (128, 1, 64)；#3 (128, 1, 64)；#4 (192, 64)；#5 (192,)；#6 (64, 64)；#7 (64,) | float16 | 连续；参数4=64，参数5=2，参数8=None，参数9=None，参数10=False，参数11=0.0 |
| NTOPS-0287 | scaled_dot_product_attention | #1 (1, 2, 128, 64)；#2 (1, 2, 128, 64)；#3 (1, 2, 128, 64) | float16 | 连续 |
| NTOPS-0458 | mm | #1 (32, 32)；#2 (32, 32) | float16 | 连续 |
| NTOPS-0498 | add | #1 (1048576,)；#2 (1048576,) | float32 | 连续 |
| NTOPS-1055 | nll_loss | #1 (8192, 4)；#2 (8192,) | #1 float32；#2 int64 | 连续；参考参数 reduction='none' |
| NTOPS-1076 | softmax | (32768, 32) | float32 | 连续；参考参数 dim=1 |

## 再生成

```bash
python evaluation/parse_plan.py
```
