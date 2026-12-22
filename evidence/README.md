# 十二月结果与证据

在根目录运行 `python -B -X utf8 tools/summarize.py`。脚本只读取此目录，用 Python 标准库核对 [20 份文件的来源与摘要](sources.tsv)，再从逐折记录计算均值与标准差。`source_id`、表中 `run`、`path` 和 `来源` 列标识历史实验档案。`source_sha256` 属于原文件，`public_sha256` 属于清理路径、字节序标记后的公开文件。权重只有哈希和历史位置。

| 定稿位置 | 输入与核对方式 |
|---|---|
| 第二章、附录 A | [三次 A0](a0/) 按时间排序。首次的前向差分不通过，修正、补充均通过。看 [核验说明](../docs/A0_LOSS_VERIFICATION.md) 了解停止梯度与单样本边界。 |
| 第三章、附录 B | [CCS 验证选模](ccs/selection.csv) 以方法、折、指标定位。与[最终分数](ccs/test/test_slots.csv)逐格核对任务、轮次及权重哈希，同一个权重可以服务多个位置。 |
| 表 3-3 至表 3-5 | 先取 `log4`，五折等权平均，标准差分母为 5。对照[九方法表](ccs/test/table1.csv)、[增益](ccs/test/gains.csv)、[失败影响](ccs/test/failure_impact.csv)。[α 对照](ccs/test/table4_alpha.csv)单列。 |
| 表 3-6、表 3-7 | [Total](total/validation.csv)、[Motor](motor/validation.csv) 仅用验证折，标准差分母为 4。每项目录的 `selection.csv`、`failures.csv` 与 `validation.csv` 分别列出选模、候选失败及折值。 |
| 实验范围 | [27 行进度](status.csv) 与 [Motor 后批记录](motor_partial/) 只用于核对终态、暂停及未开始的数量。暂停项不能填入成绩。 |
| 第四至六章、附录 C | 见[十月研究](../legacy_reference/innovation_202610/README.md)。历史核验脚本还检查了 358 条验证曲线，不能与本目录合并排名。 |

所有复算均针对已发布的数字。新的模型训练不会自动改变这套图表输入。归档数据没有逐样本预测，无法据此重做前向计算或在新指标下评价。
