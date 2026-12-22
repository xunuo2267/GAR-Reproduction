# 十月自主实验 · 训练标签污染、消融与迁移

本目录对应论文第 4 至 6 章与附录 C。2026 年 10 月 14 至 15 日完成的 358 次拟合均以**干净折内验证 MAE** 选模。其他指标取同一轮。外层测试集未用于创新选模或评价。十二月原论文复现采用另一套预处理和选模协议，请在各自阶段内比较。

## 从结果开始

在仓库根目录运行以下命令。前两条只需 Python 3.8 或更高版本的标准库。第三条需安装科学计算依赖。三条均不读取原始数据或权重。

```powershell
python -B -X utf8 legacy_reference/innovation_202610/summarize.py
python -B -X utf8 legacy_reference/innovation_202610/source/replay.py --plan
python -B -X utf8 legacy_reference/innovation_202610/source/replay.py --check-imports
```

[汇总脚本](summarize.py)从[逐轮 MAE](mae_by_epoch.csv)独立选择第一次达到最小值的轮次，核对[逐次记录](runs.tsv)的 MAE 和轮号，再按实验、种子、折、污染率和方法配对。曲线保存了 35,800 个验证值，列号从 1 开始。EXP-003 的原始轮号从 0 开始，已在汇总时加 1。逐次表末两列是原权重哈希和私有归档中的位置标识。公开包没有这些权重。

`--plan` 将配置组合与逐次记录的 358 个键比对。`--check-imports` 检查模块、训练与诊断函数的参数个数、上游目录的定位，不实例化模型。所有新实验的参数来自配置或固定实现，历史成绩仅用于汇总。

| 实验 | 矩阵与证据 | 历史观察 |
|---|---|---|
| EXP-003 自适应 α | [种子 11](source/experiments/adaptive_alpha/exp003_phase1_config.json) 10 组 × 5 折，筛选后[种子 22](source/experiments/adaptive_alpha/exp003_phase2_seed_22_config.json)、[种子 33](source/experiments/adaptive_alpha/exp003_phase2_seed_33_config.json) 各 5 组 × 5 折 | [跨种子 75 个位置](source/outputs/GAR-course-final-materials/data/adaptive_best_checkpoint_metrics.csv)包含种子 11 的 25 个位置。固定 α = 0.2 的验证 MAE 为 0.508118，熵目标 0.4 为 0.511801。筛选发生在查看首阶段后，观察仅作探索。|
| EXP-004 Wine 消融 | [GAR、均值中心与稳健中心](source/experiments/robust_gar/config.json)，[纯尺度对照](source/experiments/robust_gar/phase2b_scale_gar/config.json)，[种子 22 和 33 的扩展](source/experiments/robust_gar/phase2c/config.json) | 3 个种子 × 5 折 × 4 个污染率 × 4 种方法。H-GAR 和 Scale-GAR 在三种非零污染率下的平均验证 MAE 均低于同期 GAR。|
| EXP-005 CCS 迁移 | [数据与污染](source/experiments/ccs_stage_a/config.json)、[18 次拟合](source/experiments/ccs_stage_b/config.json)、[预测诊断](source/experiments/ccs_stage_c/diagnose.py)、[平移与梯度](source/experiments/ccs_stage_d/diagnose.py) | 仅种子 11、折 0 与 1。10% 污染时 H-GAR 两折验证 MAE 37.150549 MPa，GAR 为 37.157235 MPa。预测严重失准。训练残差中位数平移后 H-GAR 为 13.186476 MPa，这一数值仅作事后诊断。|

**Wine 验证 MAE，单位为分，越低越好。** 每个单元先按种子取五折均值，再对三个种子等权平均。最后一列先配对相减，再取均值，正值表示 H-GAR 误差较小。各列分别四舍五入。

| 污染率 | GAR | Scale-GAR | H-GAR | MH-GAR | GAR 减 H-GAR |
|---:|---:|---:|---:|---:|---:|
| 0% | 0.508339 | 0.508519 | 0.508868 | 0.508845 | −0.000530 |
| 5% | 0.531224 | 0.524624 | 0.523073 | 0.523534 | +0.008151 |
| 10% | 0.552868 | 0.542355 | 0.539726 | 0.539877 | +0.013142 |
| 20% | 0.568193 | 0.557280 | 0.553325 | 0.553168 | +0.014867 |

同一折与污染率跨种子共享污染位置和偏移，15 个位置不能当作 15 份独立研究。见[逐次表](source/outputs/GAR-course-final-materials/data/wine_all_240_best_metrics.csv)、[逐条件配对](source/outputs/GAR-course-final-materials/data/wine_paired_by_seed_fold.csv)、[CCS 逐次表](source/outputs/GAR-course-final-materials/data/ccs_stage_b_run_summary.csv)和[平移诊断](source/outputs/GAR-course-final-materials/data/ccs_stage_d_posthoc_shift.csv)。

### 训练诊断的核对范围

逐轮验证 MAE 覆盖全部 358 次拟合。求解器和梯度诊断采用了更细的逐步记录，公开包只收录其中与作图相关的字段。

- 第四章的 MH-GAR 中心求解涉及 60 次拟合、72,000 个批次。`wine_all_240_best_metrics.csv` 仅在种子 11 的 20 次拟合中保留了求解器统计。种子 22 和 33 对应列为空。核对全程收敛率和最大二分次数需要原始逐步日志。
- 第五章表 5-6 和随后按共同入选轮次截取的权重比较也依赖原始训练轨迹。用 `runs.tsv` 可核对截取区间和步数，用入选轮的验证指标无法计算全程平均权重。

### 重画论文图

依照[主说明](../../README.md)准备绘图环境。于仓库根目录运行 `python -B -X utf8 tools/plot_all.py`。第 5 章使用 [Wine 脚本](../../report/manuscript/figures/fig5_wine.py)，第 6 章使用 [CCS 脚本](../../report/manuscript/figures/fig6_ccs.py)。PNG、SVG 输出至 `build/figures/`。

[figures.zip](figures.zip) 是专为公开版本生成的绘图输入，保留 90 个精简成员。包含 Wine 20% 污染下的初始标定项、两种方法逐步分量，以及 CCS 的汇总和 H-GAR 曲线。它与[成员哈希表](inventory.tsv)配套。哈希对应筛选字段后的字节。归档中没有原始样本或权重。公开的 [21 张表](source/outputs/GAR-course-final-materials/data/) 删去了旧模型和标定文件的本机路径。绘图脚本固定读这套历史数据，独立重跑的结果应另存。

## 准备独立复现实验

### 环境与上游

历史运行环境为 Windows x64、Python 3.8.5、PyTorch 2.0.0+cpu、NumPy 1.19.2、SciPy 1.5.2、scikit-learn 0.23.2、pandas 1.1.3。下列命令用于新的 Python 3.8 x64 隔离环境。历史版本仅用于复核，安装时请使用可信的包源。

```powershell
python -m pip install -r requirements.txt
python -B -X utf8 tools/get_upstream.py
python -B -X utf8 tools/get_upstream.py --check
```

上游固定为 [DixianZhu/GAR 981c33cc589bd58559ea162b6cb7e4d42cbf3338](https://github.com/DixianZhu/GAR/tree/981c33cc589bd58559ea162b6cb7e4d42cbf3338)。训练使用 `original/GAR/models.py` 的 MLP，数学检查还需 `original/GAR/loss.py`。这两个文件均由读者按上游获取。`replay.py` 将换行规范化为 LF 后校验模型文件 SHA-256。

进入子目录后可运行 33 项合成数据检查，覆盖 α、稳健中心、值与梯度、尺度标定、污染位置及零尺度回退。此命令不训练模型，运行后返回根目录。

```powershell
Push-Location legacy_reference/innovation_202610/source
python -B -X utf8 -m unittest discover -s experiments -t . -v
Pop-Location
```

### 数据

原始数据均从 UCI 取得。原始行序、分隔符及换行影响输入校验。请按下表准备两份未修改的文件，不要经 Excel 另存。遵循 UCI 页面标注的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，引用时保留作者、来源、许可与改动说明。

| 数据与署名 | 准备方式 | 原始 CSV SHA-256 |
|---|---|---|
| Cortez 等，[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)，DOI 10.24432/C56S3T | 将官方 ZIP 中的 `winequality-white.csv` 取出放到 `data/winequality-white.csv`，4898 行观测，分号分隔 | `76C3F809815C17C07212622F776311FAEB31E87610D52C26D87D6E361B169836` |
| Yeh，[Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)，DOI 10.24432/C5PK67 | 将 UCI 的 [data.csv](https://archive.ics.uci.edu/static/public/165/data.csv) 原样保存为 `data/uci_165_data.csv`，1030 行观测，逗号分隔 | `8D4B15B6FC68CD932D745CBD663D5CEAE66DD54422E99C1E4865F2936AB7E2AF` |

### 训练命令与输出

以下是**另行启动完整训练**的命令，每行独立执行。发布整理期间仅做了无训练核查。使用全新的输出目录，预留足够空间保存逐轮、逐步日志与全部最佳权重。输入哈希不匹配、重复输出目录或数值异常会停止运行。当前入口不续跑，不执行外层测试。

```powershell
python -B -X utf8 legacy_reference/innovation_202610/source/replay.py --train 003 --csv data/winequality-white.csv --out results/oct/003
python -B -X utf8 legacy_reference/innovation_202610/source/replay.py --train 004 --csv data/winequality-white.csv --out results/oct/004
python -B -X utf8 legacy_reference/innovation_202610/source/replay.py --train 005 --csv data/uci_165_data.csv --out results/oct/005
```

[公开版入口](source/replay.py)负责读取配置、重建划分、生成污染与标定工件、调用十月训练循环并汇总。运行目录中的 `run.json` 记录命令、输入、版本与源码哈希，`partitions.npz` 记录开发集索引和折内变换统计量，`validation.csv` 为逐次最优轮指标，`by_seed.csv` 为逐种子折均值，`complete.json` 标志正常结束。异常时查看 `STOPPED.txt` 和已保存的日志。EXP-004、005 的标定记录位于 `stage_a/calibrations.json`。EXP-005 还会用本次生成的入选模型在 `stage_c/` 和 `stage_d/` 输出诊断表。不要加载未知来源的权重。

## 方法与历史边界

1. 以 `RandomState(123)` 置换原始行，前 979 条 Wine 或 206 条 CCS 留出，余下按既定顺序五折划分。每折只在训练行拟合 StandardScaler。公开入口对输入文件做全文件哈希，仅将开发行转成数值。CCS 原始特征存在跨集合相同的向量，索引互斥不能保证特征唯一。
2. [自适应 α](source/experiments/adaptive_alpha/adaptive_gar.py) 比较固定值、以优化步为单位的线性变化和基于分量熵的策略。[污染生成](source/experiments/robust_gar/pollution.py) 以干净训练标签的 IQR 除以 1.349 定标，零值依次回退到总体标准差、1 个单位。按污染率向下取整、无放回抽取位置，加或减 5 倍尺度。种子为 Wine 的 41000 或 CCS 的 51000 加 `100 × 折号 + 百分数`，代码折号从 0 开始。
3. [H-GAR 和 MH-GAR](source/experiments/robust_gar/robust_gar.py) 使用两倍尺度为 Huber 阈值，分别采用均值中心和稳健中心。[Scale-GAR](source/experiments/robust_gar/phase2b_scale_gar/scale_gar.py) 保持二次型，系数按共同初始模型首轮固定批次、加 ε 之前的分量总量比[标定](source/experiments/robust_gar/phase2b_scale_gar/calibrate.py)。每个种子、折、污染率单独标定。
4. ELU 隐层宽度 16、32、16、8。训练 100 轮，批量 256，丢弃不足整批的训练尾部。采用 SGD、初始学习率 0.1、动量 0.9、权重衰减 0.0001，第 50 与 75 轮后学习率乘 0.1。每次 Wine 共 1200 步，CCS 共 200 步。EXP-004 在种子 11 先完成 24、36、20 次，种子 22 和 33 各 80 次。该顺序解释了为何旧表不能按行号直接配对。
5. 本目录是发布整理版。保留十月算法与逐折训练函数，替换了依赖私人清单的阶段入口，整理配置和路径，增加公开复核、独立运行及结果汇总。EXP-003 种子 11 的原始清单中，`train_exp003.py` 和 `verify_exp003_results.py` 的哈希与现存 10 月 15 日版本不同。公开入口采用现存版本的训练逻辑，不能保证逐步还原早期拟合。历史表能复核选模与统计，未据此重新生成预测或验证模型权重。

