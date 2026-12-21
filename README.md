# 单纯形搜索中的异构生成与双尺度解码

[完整报告](report.pdf) · [任务三独立版](writing/task3/task3.pdf) · [答辩展示](defense/答辩展示.pdf) · [讲稿与问答](defense/讲稿与问答.pdf) · [Overleaf 工程](writing/Overleaf.zip) · [三组结果表](results/summary_abc.csv)

在 Nelder–Mead 单纯形搜索中，模型要生成离散指令、标量函数值和二维坐标。我们研究用同一个尺度描述槽位选择和连续数值误差时产生的约束，给出一个可手算的十二候选反例，并用同题实验检验拆开两个尺度的效果。

本仓库收录小组四项任务的报告和本次补充的数学与实验材料。对照所用的神经网络、权重与训练数据取自[小组原项目的固定版本](https://github.com/Xhu666/dual-sigma-interleaved-generation/tree/397a556db8a7febe79e03d2b9d8937873bc4d061)，可按下方命令下载核验。AI 辅助及分工见[研究记录](ai_usage.md)。

## 阅读索引

| 任务 | 总报告 | 可核验证据 |
|---|---|---|
| 一　分支搜索、数据及独立检查 | 1–3 页 | `data/`、`origin/generation_check.json`、`src/offline.py` |
| 二　自回归模型与主实验 | 4–7 页 | `configs/experiments.json` 的 task2，原版实现和主模型见 `origin/README.md` |
| 三　仿射子空间积分、共享约束、双尺度改动 | 8–13 页 | `protocol.md`、`src/affine_decoder.py`、`src/verify.py`、`results/checks.json` |
| 四　同题三组对照与失败分析 | 14–15 页 | `outputs/`、`results/summary_abc.csv`、`results/steps_abc.csv`、`results/branches_abc.csv` |

## 任务三的四项要求

| 要求 | 对应内容 | 报告页码与证据 |
|---|---|---|
| 概率与训练定义 | 在混合测度下推导槽位质量、条件高斯与联合负对数似然 | 第 8–9 页，[独立解码器](src/affine_decoder.py) |
| 数学原理 | 固定查询与几何表示时，十二个等距候选的双尺度单步最优损失低 0.811821 nat | 第 9–10 页，[反例与数值核验](results/counterexample.json) |
| 算法设计 | 两头共享主干。复制共享参数可恢复原模型，新增 161 个参数 | 第 9、12 页，[复制及干预实验](src/verify.py) |
| 算法验证 | 预先写下复测预测，比较 A、C，分析步数、首错和适用范围 | 第 11–13 页，[预测记录](protocol.md)、[按题配对](results/paired.json)、[机制核查](results/checks.json) |

在共享模型的 60,622 个连续目标中，槽位与数值尺度的局部偏导异号 6,130 次，其中标量 3,401 次、二维点 2,729 次。抵消指标达到 0.5 的有 224 次。这项诊断还不足以确认测试表现差异的原因。

## 主要结果

约 100 万参数，每组训练 3 轮、4,695 次更新，模型种子 46。同一批 5,000 个八对象前缀，CPU 贪心生成，失败保留在分母。各列为通过题数。

| 模型 | 可解析 | 答案正确 | 整链合法 | 联合成功 | 联合成功率 |
|---|---:|---:|---:|---:|---:|
| A　共享尺度 | 4,737 | 1,359 | 160 | 142 | 2.84% |
| B　五位小数全离散 | 4,992 | 110 | 0 | 0 | 0.00% |
| C　双尺度 | 4,998 | 1,501 | 242 | 205 | 4.10% |

单因素效应取 C 减 A。只有 C 成功 147 题，只有 A 成功 84 题，净增 63 题，其中一步题净增 62 题。按题配对重采样的 95% 区间为 0.66 至 1.86 个百分点，不覆盖训练种子的变化。B 的序列、输入、目标与网络也有变化。测试题曾用于选模后复核。任务二 3.16M 主模型的 62.18% 单列，训练规模和轮次均不同。

## 1　离线复核，约几秒

解压后从本 README 所在目录运行。推荐 Python 3.12，最低 3.11。以下命令只用标准库，无需网络、显卡或权重。输出目录及文件名可换为其他新路径。

```sh
python -B src/offline.py
python -B src/affine_decoder.py
python -B src/counterexample.py
python -B src/sample_data.py --split test --n 5 --out ../sample-test.jsonl
```

- 第一条从 5,000 个输入重新求出参考解。逐条使用预测链自己的历史回放三个模型的 15,000 个已解码序列，核对首错位置、答案误差、合法与联合标记。预期依次为 142、0、205。这里不验证字符还原、权重前向或计时。
- 第二、三条用两种实现复核固定几何反例。槽位和数值梯度为 −0.75 和 +0.75，拆开后最优单步损失降低约 0.811821 nat。完整训练模型的实现由下节固定版本提供。
- 第四条可换成 train 或 validation。省略 `--n` 可生成该划分的全部参考题。参数分布、种子与计数见 `data/splits.json`。样例见 `data/examples.jsonl`，含从 1 开始的行号和划分名，来自重建数据。位置索引从 0 开始，包含前缀。正式复测读取原始归档题。

## 2　加载原项目并用原评分器复算

[小组项目固定提交](https://github.com/Xhu666/dual-sigma-interleaved-generation/tree/397a556db8a7febe79e03d2b9d8937873bc4d061)提供原训练代码、模型、数据和权重。包内提供新增源码和按文件校验的下载器。已持有该版本时，将下文的 `../project` 换成所在仓库根目录即可。首次下载需要访问 GitHub。建议在独立的 Python 环境运行。

```sh
python origin/fetch.py ../project
python origin/fetch.py ../project --check
python -m pip install -r ../project/simplex/requirements.txt
python -B src/recheck.py --root ../project --out ../rescore
```

最后一条复制已存预测到新目录，核对同题配对、B 的字符还原、原评分器和参考链五位小数检验，再重新生成和比对 7 张 CSV。计时来自已保存记录。复核环境为 Python 3.12.16、PyTorch 2.16.0+cpu、NumPy 2.3.5 及 psutil 7.2.2。生成时间取决于机器和负载。

## 3　重新从权重生成三组完整输出

仍在本包根目录执行。先使用新目录生成 A、C，再在同一位置补 B。第二条若已看到 B 文件夹会复用该组预测。

```sh
python -B src/reproduce.py --root ../project --out ../rerun
python -B src/compare_abc.py --root ../project --ac ../rerun --out ../rerun
```

第一条还会用项目真实解码器复核单步反例、复制尺度头、求导和倍增数值尺度。B 逐字符生成，通常更耗时。结果字典见 `results/README.md`。

## 4　数据生成、模型训练与随机采样

```sh
python origin/fetch.py ../project --main --train
python origin/fetch.py ../project --main --train --check
python -B origin/generate.py ../project --out ../generated
cd ../project/simplex
python -B demo.py
python -B -m simplex.evaluate runs/3.16m/best.pt --device cpu --split validation --sample-seed 1001 --output work/sample-1001
```

以下为可选的重新训练命令，当前目录保持在原项目的第一层 simplex 内。依次训练 A、B、C 和任务二主模型。

```sh
python train_fixed.py 1m --shared --device cpu
python -m simplex.simplex_discrete 1m --device cpu
python train_fixed.py 1m --device cpu
python train.py --size 3.16m --device cpu
```

原项目的 `simplex/data.py`、`solver.py`、`checker.py` 分别负责生成、求解和检查，`joint_scalar.py` 及 `joint_mixed.py` 实现概率模型，`simplex_discrete.py` 实现全离散链。详细目录、权重路径和各组单独评测命令在 [原项目说明](origin/README.md)。从头训练受硬件和调度影响，主模型的历史续训设置见 `configs/experiments.json`。本包采用已训练权重复评。

## 5　修改报告与核对记录

将 `writing/Overleaf.zip` 作为新项目导入，主文件为 main.tex，使用 XeLaTeX 编译两次。第 1 至 7 页保留组员提供的 PDF，替换 part12.pdf 可更新。第 8 至 15 页在 main.tex 和 part4.tex 内编辑。图 4 的矢量图已内置，重画可用 `python writing/figure.py`，需 NumPy、contourpy、reportlab。另有 `writing/integrate/` 供将任务三独立插入其他中文 LaTeX 工程。

`protocol.md` 保留 A/C 新复测前的预测和分析约定。B 另行补测。`ai_usage.md` 记录小组已有工作、AI 协助与证据范围。所有推理只读取题目前缀和模型自己的历史，参考求解器仅用于数据和评测。

## 报告源码与展示材料

- [总报告主文件](writing/latex/main.tex) 和 [任务四源文件](writing/latex/part4.tex) 可直接浏览。进入 `writing/latex` 目录后对 main.tex 运行两次 XeLaTeX 即可编译。
- [任务三独立源码](writing/task3/main.tex) 单独使用页码 1–6。汇总报告中的对应内容在第 8–13 页，页码与参考文献编号按总报告编排。
- [逐页讲稿](defense/逐页讲稿.md) 与 [答辩问答](defense/答辩问答.md) 可直接编辑。放映版共 8 页。
