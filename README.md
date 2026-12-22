# 梯度对齐回归的算法复现与鲁棒性改进研究

如果一个模型把所有混凝土试件的强度都高估 5 MPa，它仍可能准确排出试件的强弱。回归损失怎样同时约束预测水平和样本间差异？当一部分训练标签被污染时，原有的差异项还能起作用吗？

本项目部分复现 Zhu、Yang 与 Jerby 的 [Gradient Aligned Regression via Pairwise Losses（ICML 2025）](https://proceedings.mlr.press/v267/zhu25x.html)，核对论文、作者代码和梯度，再用 Huber 惩罚改造差异项。**GAR 在混凝土九方法比较中取得四项最优测试均值。改进方法 H-GAR 在白葡萄酒标签污染实验中减小了验证误差，但这一优势没有稳定迁移到混凝土。**

[十二月复现步骤](docs/REPRODUCE_A.md) · [十月创新与消融](legacy_reference/innovation_202610/README.md) · [数学核验](docs/A0_LOSS_VERIFICATION.md) · [数据、许可与上游](docs/SOURCES.md) · [结果索引](evidence/README.md)

## 先用已有结果核对论文

以下命令在仓库根目录运行。只需 Python 3.8 或更高版本的标准库，无需下载原始数据、安装 PyTorch、加载权重或重新评价测试集。电子附件内的 `02_Code/` 就是仓库根目录。首次解压后可先用 `python -B -X utf8 tools/check_package.py` 核对[文件摘要](SHA256SUMS)、脚本语法、本地链接及入口路径。该检查适用于未改动的分发版本。

```powershell
python -B -X utf8 tools/summarize.py
python -B -X utf8 legacy_reference/innovation_202610/summarize.py
python -B -X utf8 legacy_reference/innovation_202610/source/replay.py --plan
```

第一条从逐折结果核对 420 个验证选模位置和 180 个已存测试分数，打印汇总表。第二条从 35,800 个逐轮验证 MAE 重建 358 次历史拟合的入选轮次，再计算消融差值与迁移诊断。第三条核对十月实验配置与运行表的对应关系。正常退出码为 0，遇到校验差异请先检查版本、文件完整性与换行。

## 结果如何解读

### 1. 十二月复现 · 混凝土抗压强度（CCS）最终测试

每种方法在开发集做五折验证。每折按 MAE、RMSE、Pearson、Spearman **分别选模**，冻结后一次性在相同的 206 条外层样本上评价。九种方法共 180 个位置，对应 155 份不同权重。表中为五折均值（总体标准差），误差单位为 MPa。每折先按作者日志保留四位小数，再汇总到三位小数。

| 方法和来源 | MAE ↓ | RMSE ↓ | Pearson ↑ | Spearman ↑ |
|---|---:|---:|---:|---:|
| GAR · 原论文 | 4.603 (0.075) | 6.222 (0.148) | 0.929 (0.004) | 0.931 (0.003) |
| **GAR · 本次复现** | **4.608 (0.085)** | **6.192 (0.142)** | **0.929 (0.003)** | **0.931 (0.003)** |
| RNC · 本次复现 | 4.773 (0.108) | 6.370 (0.092) | 0.923 (0.002) | 0.927 (0.004) |
| Huber · 本次复现 | 4.793 (0.336) | 6.460 (0.407) | 0.923 (0.009) | 0.924 (0.005) |

![论文图 3-1，CCS 上 RNC、Huber 与 GAR 的逐折误差差值](docs/figures/fig3_1.png)

图中正值表示 GAR 误差较小。GAR 的 MAE 比 RNC 低 3.45%，但第 2 折方向相反。36 个方法与指标组合中，13 个均值和原文印刷值一致，12 个均值与标准差同时一致。作者缓存有 10 条外测输入与开发集重合，且五组模型共享同一测试集。结论限于作者缓存下的统计对照，不能把五折看作五次独立外测。

[九法完整结果](evidence/ccs/test/table1.csv) · [逐折分数与权重指纹](evidence/ccs/test/test_slots.csv) · [失败候选处理](evidence/ccs/test/failure_impact.csv)

### 2. 十二月复现 · Parkinson 仅报告验证

| 评分目标 | 方法 | MAE ↓ | RMSE ↓ | Pearson ↑ | Spearman ↑ |
|---|---|---:|---:|---:|---:|
| Total | Huber | **2.4782** | 4.6182 | 0.9013 | 0.8919 |
| Total | GAR | 2.7055 | **4.3393** | **0.9167** | **0.9090** |
| Motor | MAE | 2.0012 | 3.5009 | 0.9014 | 0.8996 |
| Motor | MSE | 2.8333 | 4.1125 | 0.8636 | 0.8624 |
| Motor | GAR | **1.6852** | **2.7642** | **0.9408** | **0.9389** |

[Total 九法](evidence/total/validation.csv)全部完成验证核验。[Motor](evidence/motor/validation.csv)只报告已核验的三法。Motor 共处理 1,583/2,025 项，其中 1,271 项跑满、312 项数值失败。后批第 909 项停在第 27 轮，未形成九方法总表。[逐方法状态](evidence/status.csv)

两项评分的外层测试均封存。为贴近作者实现，特征标准化使用了全体 X 的统计量，行级划分也未保证受试者隔离。表中为验证均值，完整表另报样本标准差。

### 3. 十月独立研究 · 污染、消融和失效

这组实验早于十二月复现。每折只用训练行拟合特征变换，用**干净验证 MAE** 选一个轮次。所有比较均使用同期、同折、同种子、同污染条件下的对照。

普通 GAR 的差异项可以写成批内中心化残差的半平方均值。**H-GAR** 保留均值中心，用 Huber 惩罚限制大残差的影响。Scale-GAR 只调整平方项尺度，MH-GAR 还把均值中心改为 Huber 位置估计。阈值取干净训练标签尺度的两倍，污染对随机选中的训练标签加减五倍尺度，因此结论依赖能在注入污染前定标的实验条件。

| 实验 | 规模 | 得到的证据 |
|---|---:|---|
| EXP-003 · 自适应 α | 100 次 | 首阶段筛选后保留 75 个跨种子位置，没有观察到相对固定 α = 0.2 的稳定优势。 |
| EXP-004 · Wine 白葡萄酒 | 240 次 | 3 个种子 × 5 折 × 4 档污染 × 4 法。5%、10%、20% 下，H-GAR 的验证 MAE 比同期 GAR 分别低 0.008151、0.013142、0.014867 分。 |
| EXP-005 · CCS 迁移 | 18 次 | 单种子、两折、三档污染、三法。受污染时预测几乎不随样本变化，H-GAR 相对 GAR 的差值随折改变方向。诊断复用入选模型。 |

![论文图 5-1，白葡萄酒验证 MAE 增量和逐对差值](docs/figures/fig5_1.png)

三档非零污染下，H-GAR 每档均在 15/15 个配对中优于 GAR。20% 污染下，Scale-GAR 相对 GAR 的平均 MAE 降幅达到 H-GAR 降幅的 73.4%。H-GAR 比 Scale-GAR 平均再降低 0.003955 分。两者仅在初始化时匹配平均尺度，训练中的分量和权重仍会变化，因此只能用这一比例比较平均降幅。干净条件下，H-GAR 的 MAE 反而比 GAR 平均高 0.000530 分。更换中心的收益也不稳定。种子共享验证折和污染位置，配对结果只作描述。

![论文图 6-1，混凝土迁移中验证误差的分解与平移诊断](docs/figures/fig6_1.png)

10% 污染下，CCS 的 H-GAR 两折验证 MAE 为 37.150549 MPa。用训练残差中位数作事后平移，MAE 降至 13.186476 MPa。整体平移能减小水平偏差，却无法增大预测离散度。平移后的数值只用于解释失效。

[逐次运行表](legacy_reference/innovation_202610/runs.tsv) · [方法、数据和对照](legacy_reference/innovation_202610/README.md) · [诊断输入表](legacy_reference/innovation_202610/source/outputs/GAR-course-final-materials/data/)

## 搭建实验环境

历史环境为 Windows x64、Python **3.8.5**、PyTorch **2.0.0+cpu**。十二月入口会检查 Python 与数值库版本。以下为 PowerShell 示例，先准备 Git 和可使用的 64 位 Python 3.8.5，确认 `python --version` 后建独立环境。若本机有 Conda，也可用 `conda create -n gar385 python=3.8.5 pip` 和 `conda activate gar385` 代替创建与激活 venv。

```powershell
python --version
git --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -B -X utf8 experiments/check_release.py
python -B -X utf8 legacy_reference/innovation_202610/source/replay.py --check-imports
```

[依赖表](requirements.txt)固定主要库版本，[PyTorch CPU 包](https://download.pytorch.org/whl/cpu/torch/) 来自官方源。旧环境只用于隔离复核，请勿加载来源不明的权重。这里列的是研究代码用到的依赖，若单独运行作者仓库的其他示例，请按照其说明另行配置。

### 重画论文的 9 幅图

```powershell
python -B -X utf8 tools/plot_all.py
```

在 `build/figures/` 生成 PNG 和 SVG，重复执行会更新该目录。优先使用宋体与 Times New Roman，其他环境可安装 Noto Sans CJK SC。字体与渲染库差异可能改变版面。图 1-1 和 4-1 来自构造示例与公式，图 3-1 读取已存外测分数，图 5-1 至 6-3 读取十月精简归档。[绘图代码](report/manuscript/figures/)

### 获取上游并核对数学实现

阅读[数据、许可及获取说明](docs/SOURCES.md)后执行。第一条从作者仓库取固定提交的必需文件，其余步骤做本地核验。

```powershell
python -B -X utf8 tools/get_upstream.py
python -B -X utf8 tools/get_upstream.py --check
python -B -X utf8 experiments/check_release.py --upstream
python -B -X utf8 tests/verify_gar_loss.py
```

作者实现对缩放因子停止梯度。直接扰动前向返回值时因子会被重算，首次差分核验因此失败。改为对完整目标做中心差分后，9 个非退化组合通过，最大差约 5.71 × 10⁻¹⁰。另记录 18 个边界观察，包含单样本标准差非有限的情形。[三次历史报告](evidence/a0/)与新检查生成的 `results/a0/` 分开保存。

## 从头开展独立复现

训练、诊断和最终评价分步列在以下手册。请用新的工作目录，按阶段审查预算、诊断异常和冻结选模。**只核对论文时，到这里即可停止。** 本项目历史运行已结束或暂停，未提供全量权重或通用断点。移植版没有重新训练验证。

1. [十二月复现操作手册](docs/REPRODUCE_A.md)给出 CCS 两批训练、验证复核、冻结与一次最终评价，以及 Total 九种方法和 Motor 三种方法的验证命令。使用 `original/GAR/data/` 中的作者缓存。每方法 225 个候选、每候选最多 100 轮，CPU 和磁盘成本见手册。
2. [十月自主实验操作手册](legacy_reference/innovation_202610/README.md)给出 UCI 白葡萄酒及混凝土 CSV 获取方式、摘要、三套训练入口、诊断产物和历史版本缺口。Wine 实验使用 4,898 条白葡萄酒记录。
3. 按[实验协议](protocols/EXPERIMENT_PROTOCOL.md)保留逐轮记录。公开的 `evidence/` 和十月归档对应论文历史结果，绘图脚本不自动改用新运行。

## 仓库导航

| 目录 | 内容 |
|---|---|
| [src](src/) · [configs](configs/) · [experiments](experiments/) | 模型与损失适配、数据隔离、冻结参数、分批执行及审计 |
| [tests](tests/) · [tools](tools/) | 数值核验、定向测试、上游获取、结果复算与重画 |
| [evidence](evidence/README.md) · [legacy_reference](legacy_reference/innovation_202610/README.md) | 十二月证据和十月独立实验 |
| [docs](docs/) · [report](report/manuscript/figures/) | 复现手册、正文示例图和绘图源码 |
| [AGENTS.md](AGENTS.md) · [protocols](protocols/) · [workflow](workflow/AGENT_WORKFLOW.md) | 项目协作规范、决策记录和审计规则草案 |

本仓库仅覆盖报告中实际研究的实验。未将原论文其余数据集、合成实验和未完成的 Motor 后批列为复现成功。私人协作记录仅随课程电子附件提交。
