# 上游、数据与再分发范围

## 论文和代码

- 原文为 Zhu、Yang 与 Jerby 的 [Gradient Aligned Regression via Pairwise Losses，ICML 2025](https://proceedings.mlr.press/v267/zhu25x.html)。[原文 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhu25x/zhu25x.pdf) 的表 1、表 4 对应 [ccs_table1.json](../configs/ccs_table1.json)。该文件中的 `docs/papers/zhu25x.pdf` 是原始来源标识。复算汇总无需 PDF，若自备 PDF，冻结程序会检查配置中记录的摘要。
- 作者仓库 [DixianZhu/GAR](https://github.com/DixianZhu/GAR) 固定在 [981c33cc589bd58559ea162b6cb7e4d42cbf3338](https://github.com/DixianZhu/GAR/tree/981c33cc589bd58559ea162b6cb7e4d42cbf3338)。已核对本地 Git 对象。该提交根目录未见 LICENSE，README 未给出整库再分发许可。遵循 [GitHub 对无许可仓库的说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)。本项目提供独立实验代码、参数、分析和获取工具，未附作者文件、上游数据缓存或笔记本。
- 本项目未指定开放源代码许可证。公开阅览与二次分发的条件应分别确认。数据、作者代码、依赖和本项目自编内容各自适用其权利人的条款。使用已发表的结果请同时注明原论文和数据来源。

## 固定输入

先确认使用条件。在项目根目录运行下列命令，要求 Git 在 PATH 中。

```powershell
python -B -X utf8 tools/get_upstream.py
python -B -X utf8 tools/get_upstream.py --check
```

[脚本](../tools/get_upstream.py)将指定提交浅取到临时 Git 仓库，逐个读取 Git 对象。只在 [10 项 SHA-256](../tools/upstream.json) 全部匹配后放入 `original/GAR/`。以原始字节传递，可避免换行转换。目录已存在时只核对，不补写。若网络不可用，已有包含该提交的 Git 克隆时，将第一条改为 `python -B -X utf8 tools/get_upstream.py --repo "已有克隆目录"`。无论哪种方式，都不要加入版本控制。

| 文件 | 作用 |
|---|---|
| `loss.py`、`models.py` | 普通 GAR 与其他作者损失、MLP 定义 |
| `main.py`、`utils.py`、`dataset.py`、`GAR-analysis.ipynb` | 训练、数据、模型选择和精度规则的参照。此处无需运行原作者入口 |
| `data/CCS.npz` | 十二月 CCS 使用作者提供的固定开发 / 测试缓存。原始构造和预处理未完全追溯 |
| `data/parkinson.npz` | 十二月两项评分共享固定行序，按目标分别导出开发侧数据 |
| `data/sine.npz`、`data/sq_sine.npz` | 合成数据参考，成本校准不计入论文主实验 |

## 原始数据的署名

下列 UCI 页面均标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用、转换或再分发时保留署名、来源、许可链接和改动说明。该许可不据此延伸到作者实现或整个 Git 仓库。公开材料仅保留本项目的实验统计、摘要和必要的作图输入。

| 数据集与作者 | 标识 | 本项目使用方式 |
|---|---|---|
| Yeh, I. [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) | [10.24432/C5PK67](https://doi.org/10.24432/C5PK67) | 十二月读上游缓存。十月 EXP-005 使用 [UCI CSV](https://archive.ics.uci.edu/static/public/165/data.csv)，保存至 `data/uci_165_data.csv` |
| Tsanas, A. 与 Little, M. [Parkinsons Telemonitoring](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) | [10.24432/C5ZS3N](https://doi.org/10.24432/C5ZS3N) | 十二月读上游缓存。以行划分，不能据此推断新受试者上的表现 |
| Cortez, P.、Cerdeira, A.、Almeida, F.、Matos, T. 与 Reis, J. [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) | [10.24432/C56S3T](https://doi.org/10.24432/C56S3T) | 十月 EXP-003 和 004 用官方压缩包中的白葡萄酒文件 `data/winequality-white.csv`，4,898 行。作者另有 6,497 行的 Wine 缓存，规模与红、白葡萄酒合计相符 |

十月实验在折内拟合变换，污染仅施加在对应训练标签上。两份 CSV 的字节摘要、复跑参数与划分见[十月说明](../legacy_reference/innovation_202610/README.md)。原始行序、换行或分隔符变化都会改变文件摘要。不要通过表格软件另存后替代原件。未纳入正文的第三方图片、药敏数据和预训练权重不属于本项目的运行输入。
