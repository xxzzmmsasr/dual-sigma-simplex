# 实验数据字典

统一表为 `summary_abc.csv`。原始输出在上一级目录的 `outputs/`，所有测试题按相同顺序排列。

## 数据与读表

- `outputs/B/metrics.json` 与 `outputs/B/predictions.jsonl` 为仓库原评估器输出。B 将数值按五位小数逐字符表示，整数预算保留。输出的 token 存在 `output_ids`，`sequence` 中前 8 项是评分所用的原始题目。
- `summary_abc.csv` 每行一个模型，原始计数与百分率并列。分母为全部测试题。答案正确要求可解析、点欧氏距离与标量绝对误差均小于 0.1。整链合法要求精确指令、类型与结束位置匹配且通过独立回放，回放数值误差可等于 0.1。联合成功要求答案和整链均通过。连续误差以各组可解析题为样本，在原单位下求均值。
- `length_match` 对比还原后的对象长度，`type_match` 逐位只分符号、标量与二维点，所有字符串均作符号，`matched` 进一步要求每个符号相同。`first_three` 检查起始三个函数值均为标量且与真实值之差不超过 0.1。它们是独立诊断项，均未过滤解析失败的题。B 的格式异常串按仓库解码规则保留为字符串占位符。
- `mean_output_objects`、`mean_reference_objects` 不计输入。后缀为 `positions` 的列按模型本身的生成位置计算，A、C 一个对象一个位置，B 每个离散 token 一个位置。仅 `full_reference_positions` 包含输入。结束符计入长度。
- `archived_train_s_mps` 取自原仓库 `task4/results.csv` 的 MPS 训练记录。`free_s_cpu` 取自本次各模型 CPU 自由生成、评分及写盘时间，排除权重加载与真实前缀评估。单次运行的执行时间受系统负载、批处理、生成长度与终止检测频率影响。
- `paired_abc.csv` 按题计算后者减前者的联合成功率差、答案正确率差。例 `C-A` 的 `first_only` 仅 A 成功，`second_only` 仅 C 成功。95% 百分位区间对题目配对重采样 50,000 次，随机种子 20261221，用三点经验分布的多项抽样实现。区间不包含训练种子变动。三组均只使用一个训练种子。
- `branches_abc.csv` 用参考链包含的动作分组，一题在每种动作下最多计一次，组间重叠。`steps_abc.csv` 用参考中 REFLECT 次数分组，2+3 为合并行。均为描述性结果。
- `checks_abc.json` 记录权重和测试文件摘要、复核样本数及五位小数参考链的检查。该项只把原精度参考输出按 B 的格式转写再还原，输入原样保留用于评分，无法排除输入舍入导致模型预测改变的可能。

## 任务三专项核验

`summary.csv` 为 A、C 明细。`paired.csv` 给出每题成败，`paired.json` 给出配对汇总，`branches.csv` 按动作列出两组交叉成功数。`checks.json` 是复制、倍增尺度和梯度的实测记录，`counterexample.json` 对照解析式和解码器。`repeat_check.json` 比较两次 A、C 确定性推理，计时只取第一次。
