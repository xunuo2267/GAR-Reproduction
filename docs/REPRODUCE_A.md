# 十二月复现流程

在仓库根目录执行，命令以 PowerShell 为例。只核对论文数值时，使用[首页](../README.md)的离线汇总和图表命令即可。`evidence/` 是现有证据，`results/` 留给新执行。下文所有数据处理、训练、逐模型验证与最终评价都应在独立的干净工作副本中按需分步执行。历史决策编号标识协议来源，授权范围见[实验协议](../protocols/EXPERIMENT_PROTOCOL.md)。**课程项目已暂停大规模实验，CCS 原有的一次测试授权已用完。**

## 1. 环境和只读检查

采用 64 位 Python 3.8.5、PyTorch 2.0.0+cpu、NumPy 1.19.2、SciPy 1.5.2、scikit-learn 0.23.2、psutil 5.7.2，Git 在 PATH 中。安装方法见首页。原实验在 Windows CPU 上执行，其他系统的数值、资源监测和断点恢复未验证。建议使用较短的目录名，如 `GAR`，以免多层检查点超过系统路径长度限制。

```powershell
python -B -X utf8 experiments/check_release.py
python -B -X utf8 tests/test_release_pins.py
python -B -X utf8 tests/test_pt_data.py
python -B -X utf8 tests/test_pm_data.py
```

首条检查 `src/`、`experiments/` 和 `tests/` 文件的语法、配置指纹和网格维度，导入环境依赖并打印版本。后面三项使用临时文件和人工数据，分别检查摘要变更、Total 按列读取、Motor 与 Total 划分一致性。

按首页的授权和获取说明准备固定提交 `981c33cc589bd58559ea162b6cb7e4d42cbf3338`。`tools/get_upstream.py` 会访问上游，在本地建立 `original/GAR/`。若已准备好，可从 `--check` 开始。

```powershell
python -B -X utf8 tools/get_upstream.py
python -B -X utf8 tools/get_upstream.py --check
python -B -X utf8 experiments/check_release.py --upstream
python -B -X utf8 tests/verify_gar_loss.py
python -B -X utf8 -m unittest discover -s tests -p test_ccs_six_losses.py
python -B -X utf8 -m unittest discover -s tests -p test_ccs_d008.py
```

`--upstream` 比对四个源码文件、分析笔记本和两份主实验缓存的字节摘要，不解包 NPZ。随后应用原环境门禁，生成六份候选清单并检查任务 ID，检查运行时应保存的代码文件和核心入口导入。`test_ccs_d008.py` 使用人工标量及模拟模型，尚未生成自己的九方法验证清单时会明确跳过依赖该表的测试。不要把无筛选的全套测试当作只读检查，部分历史单元测试包含优化器步或需要本地运行档案。

[数学核验](A0_LOSS_VERIFICATION.md)只用人工 float64 张量。`tests/verify_gar_loss.py` 在 `results/a0/gar_loss_*/report.json` 同时输出附录 A 表 A-1 的两个误差列。`max_forward_finite_difference_abs_diff` 对每次扰动重新计算停止梯度的缩放因子，`max_unscaled_finite_difference_abs_diff` 对未缩放的完整目标差分。通过判据使用后者。可对照[首次记录](../evidence/a0/gar_loss_20261212_190411_4912397d/report.json)中的 `max_finite_difference_abs_diff` 和[补充记录](../evidence/a0/gar_loss_20261212_190527_971dc0ec/report.json)中的完整目标误差。18 个边界观察单列，包含单样本标准差非有限的情形。

## 2. 复现条件与选模

每个实验分两批。前批为 MAE、MSE、GAR，后批为 Huber、Focal-MAE、Focal-MSE、RankSim、RNC、ConR。每种方法按 3 个权重衰减、5 个学习率、5 折、3 条参数轨迹展开 225 个候选。MAE 和 MSE 保留作者循环中的三次轨迹。每个候选至多 100 轮。脚本使用 SGD、动量 0.9、batch 256、里程碑 50 和 75、衰减因子 0.1、训练批丢弃尾部、验证批保留全部样本。Torch 与 NumPy 的调用级种子为 123。RankSim 还使用独立的 Python 随机状态，每次新实验在训练前归档，未提供原运行的二进制状态。

| 数据和阶段 | 配置 | 计划候选 | 时间上限 | 产物上限 |
|---|---|---:|---:|---:|
| CCS 前批 | [ccs_paper5.json](../configs/ccs_paper5.json) | 675 | 4 h | 2 GiB |
| CCS 后批 | [ccs_six.json](../configs/ccs_six.json) | 1,350 | 8 h | 4 GiB |
| Total 前批 | [pt_a.json](../configs/pt_a.json) | 675 | 8 h | 30 GiB |
| Total 后批 | [pt_b.json](../configs/pt_b.json) | 1,350 | 36 h | 60 GiB |
| Motor 前批 | [pm_a.json](../configs/pm_a.json) | 675 | 8 h | 6 GiB |
| Motor 后批 | [pm_b.json](../configs/pm_b.json) | 1,350 | 30 h | 12 GiB |

表内为各自预算。Parkinson 启动还要求卷上为结果预算以外保留 16 GiB，Total 后批空目录启动约需 76 GiB 可用空间。主入口使用 4 个 CPU 线程、1 个算子间线程、0 个数据加载子进程，启动要求可用内存至少 3 GiB，运行低于 2 GiB 会触发资源保护。预留空间以当次审核为准。

每种方法在每折中分别最小化验证 MAE、RMSE，最大化 Pearson、Spearman。严格改进才更新，平局保留最早候选。确定为数值失败的候选提前结束，保留失败前已核验的有效轮次，补偿后续采样随机数。常数预测对应的相关系数单项缺失。其他异常须停止并保留现场。各组验证结果报告五折均值和样本标准差。**各指标可能使用不同模型**，切勿将其当成同一模型的四项同时表现。

训练输出含 `config.json`、`tasks.json`、`manifest.json`、`source_snapshot/` 和 `fits/`。运行中会生成路径、环境元数据、上游文件副本和权重，整个 `results/` 应保留在本机。只加载自己生成的可信检查点，不要把历史日志复制进新实验目录。每一步确认退出码为零和文件完整后再执行下一步。出现 `INCIDENT.json`、哈希不符或输出冲突时停止。以下命令展示从零开始且没有系统故障的路径。

## 3. CCS 九方法的训练和验证

本节开始会真正训练。`CCS.npz` 中的 `trX/trY` 是 824 条开发数据，仅转为 float32。顺序五折，MLP 宽度 8–16–32–16–8–1。测试数据另有 206 条，验证期间不打开测试数组。

```powershell
$first = "results/A/A2a_CCS/paper5/ccs_20261213_d006_io_resume"
$second = "results/A/A2b_CCS/paper5/ccs_six_fresh"
$nine = "results/A/A2b_CCS/paper5/nine_audit"
python -B -X utf8 -u experiments/run_ccs_paper5.py --run-dir $first
python -B -X utf8 experiments/audit_ccs_run.py $first
python -B -X utf8 experiments/summarize_ccs_grid.py $first
python -B -X utf8 -u experiments/run_ccs_six.py --run-dir $second
python -B -X utf8 experiments/audit_ccs_run.py $second
python -B -X utf8 experiments/summarize_ccs_grid.py $second
python -B -X utf8 experiments/verify_ccs_selection.py --output $nine $first $second
```

`$first` 名称由后批配置的 `reference_run` 指定，即使从零训练也使用该目录名。日期属于历史协议标签，实际时间写入新清单。两次 `audit_ccs_run.py` 复核有效权重、验证预测和初始化随机状态，`summarize_ccs_grid.py` 汇总失败与进度。最后从逐轮记录重建 180 个验证位置。查看 `$nine` 的 `SELECTION_AUDIT.json`、`validation.csv`、`selection.csv` 和 `failures.csv`，核对候选、缺项和差值。

## 4. CCS 独立实验的一次性最终评价

只有在**独立复现实验**中完成上述步骤并另行决定开展最终评价时才用本节。课程已有测试结论由随附表格核对。保留上节 PowerShell 变量，在新实验中再次复核验证清单并冻结输入。

```powershell
$final = "results/A/A2c_CCS/d008_20261215"
python -B -X utf8 experiments/verify_ccs_selection.py --output "$final/preflight" $first $second
python -B -X utf8 experiments/ccs_final.py freeze
```

检查两次验证审计一致、无缺项，复核 `FREEZE.json` 与打印出的 SHA-256。冻结之后不得改动输入。下列第一行只计算文件摘要，第二行将使用测试标签。评价脚本先检查冻结文件及模型指纹，在解包测试数组前独占创建 `test_once/`，每份唯一权重只做一次前向，逐位置计算同名指标。若已占用或运行失败，保留现场且不重复开封。

```powershell
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath "$final/FREEZE.json").Hash.ToLowerInvariant()
python -B -X utf8 experiments/ccs_final.py evaluate --freeze-sha256 $digest
```

仅在同一实验生成了完整的标量事件后，使用以下两行还原汇总表。它们不再读取测试数组。第一行输出到新建的 `$final/tables/`，第二行独立复核常规完整五折表。出现缺失或回退时需单列原因，不能强行套用常规表检查。

```powershell
python -B -X utf8 experiments/ccs_final.py audit
python -B -X utf8 experiments/check_ccs_final_tables.py
```

[论文对照值](../configs/ccs_table1.json)来自 GAR 原论文表 1 和表 4。`test_slots.csv` 保留逐折数值，`table1.csv` 按作者四位小数日志计算五折均值与总体标准差。另有 `table4_alpha.csv`、`failure_impact.csv` 和完整时的 `gains.csv`。五组模型共用同一个测试集，表中检验值仅用于对照原文，不能解释为五次独立外测。缓存预处理来源未完全确认，且原运行发现 10 条测试输入与开发集特征完全相同。

## 5. Parkinson Total 验证

`parkinson.npz` 的 `ids` 前 1,175 行封存，后 4,700 行按原顺序五折，每折 3,760 训练、940 验证。`prepare_pt_a.py` 通过字节偏移仅读取开发行的 Total 目标（列 1）。为对齐作者，特征按全部 5,875 行计算均值和标准差，再取开发行。因此使用了验证和封存样本的特征统计，且未经受试者隔离确认。仅作作者兼容比较。MLP 宽度 19–128–256–128–64–1。

```powershell
python -B -X utf8 experiments/prepare_pt_a.py
python -B -X utf8 tests/verify_pt_rng.py --output results/A/PT-a/paper5/rng_selfcheck.json
python -B -X utf8 -u experiments/run_pt_a.py
python -B -X utf8 experiments/audit_pt_a.py
python -B -X utf8 -u experiments/run_pt_b.py
python -B -X utf8 experiments/audit_pt_b.py
python -B -X utf8 experiments/merge_pt_total.py
python -B -X utf8 experiments/budget_motor.py
python -B -X utf8 experiments/verify_pt_total.py
```

第二行只使用人工数据检查随机序列。前后批默认分别写入 `results/A/PT-a/paper5/pt_20261215_d009` 和 `results/A/PT-b/paper5/pt_20261215_d010`。两次审计默认使用上述未中断目录。合并表在 `results/A/PT-b/paper5/nine_audit/`。`budget_motor.py` 根据 Total 成本生成 `motor_budget.json`，供 `verify_pt_total.py` 复核，不启动 Motor。此流程无测试评价入口。

## 6. Parkinson Motor 的证据边界

依赖上节 Total 合并审计。开发行读取原始 Motor 目标（列 0），使用同一特征处理与折号。论文只报告前批的三个方法。

```powershell
python -B -X utf8 experiments/prepare_pm.py
python -B -X utf8 -u experiments/run_pm.py PM-a --segment 0
python -B -X utf8 experiments/audit_pm.py --run-dir results/A/PM-a/paper5/pm_a_d011_r000 --output results/A/PM-a/paper5/audit
```

前批 `audit/validation.csv` 为三个方法、四个指标的五折结果。原项目后批仅处理 908 项，第 909 项停在第 27 轮。两批共处理 1,583 项，未形成 Motor 九方法完整验证。原暂停点没有公开可续跑的模型文件。

**Motor 的论文复现步骤到前三种方法为止。** 后六种方法（PM-b）保留执行源码和中断核验逻辑。`experiments/audit_pm_b.py` 与 `src/local_recovery.py` 依赖原运行的首段中断记录和 165 秒计时预留，直接用于全新、无中断的运行会在审计阶段失败。核对后批进度可在仓库根目录运行 `python -B -X utf8 tools/summarize.py`，该命令读取归档中的 908 条计时记录和暂停记录。

## 7. 发布适配和复现限度

- `configs/` 保留原冻结模板，含当时的审批编号与历史指纹。新导出的清单含新的时间、解释器、路径及代码摘要，内容天然会变。[发布指纹工具](../src/release_pins.py)核对开发数组、预处理及划分的原始固定摘要，再为本次导出和审计生成互斥写入的 `.sha256` 文件。后继批次将本地摘要写入自己的 `config.json`。指纹用于发现误改，不能验证文件提供者的身份。
- 划分校验使用原校准记录中保留的数组摘要，不再依赖旧主机校准目录。CCS 复核保留双重验证、方法与折覆盖、权重指纹和开封限制。新运行的完成数、失败数、唯一权重数和有效轮次由真实记录核对，原运行的故障接续链仅适用于相应旧档。原论文 PDF 不随项目发布，若自行置于 `docs/papers/zhu25x.pdf`，冻结时还会核对其 SHA-256。
- 原始运行中的数值失败、系统中断和 RankSim 随机状态无法逐事件还原。`resume_*`、`recover_*`、`review_*`、`diagnose_ccs_failure.py`、`check_ccs_d006_failure.py` 等保留为历史实现参考，依赖对应故障现场。旧多批自动运行入口已禁用，本机调度、进程接管和系统注册脚本未发布。`configs/local_jobs/PM-b.json` 和资源检查代码仅保留后批恢复策略供核对。
- `ccs_cpu_p2d_calibration.py`、`ccs_cpu_fold1_calibration.py` 和 `sine_parkinson_cpu_calibration.py` 仅用于历史 CPU 成本校准，含优化器步骤，排除在论文主结果之外。最后一个脚本需先以 `prepare` 子命令导出校准数据，再以 `calibrate --run-dir` 指定输出目录。其 Parkinson 校准使用折内训练特征统计，和主实验全 X 标准化不同。新主实验不依赖执行校准。
- 发布核验覆盖配置、导入、命令参数、源码摘要、人工张量的数值及梯度、合成数据隔离和部分文件写入检查。未从零重训，未重评测试集，没有通过整套新训练检验长时间运行、恢复与最终评价流程。请将新运行与仓库中的历史证据分开报告。

