# 原始代码、数据与权重的复现说明

小组的[原项目固定版本](https://github.com/Xhu666/dual-sigma-interleaved-generation/tree/397a556db8a7febe79e03d2b9d8937873bc4d061)含生成器、参考求解器、独立轨迹检查器、模型、训练脚本和归档权重。这里的下载器从这次提交读取单纯形任务需要的文件，按 `manifest.json` 核对每份文件的大小和 SHA-256。下载器不会执行下载到的代码，也不会替换已有的不同版本。

## 1　获取和核对

以下命令从提交包根目录执行。推荐独立的 Python 3.12 虚拟环境。为避免与已有项目冲突，示例把原始代码放在提交包旁边的一个新目录。网络需能访问 raw.githubusercontent.com。

```sh
python origin/fetch.py ../project
python origin/fetch.py ../project --check
python -m pip install -r ../project/simplex/requirements.txt
```

默认下载 31 份文件，约 19 MB，足够用三组 1M 第三轮权重完成统一测试。要重建数据、检查主模型或从头训练，可补齐下列两组文件，先前已通过核对的文件会复用。

```sh
python origin/fetch.py ../project --main --train
python origin/fetch.py ../project --main --train --check
```

- `--main` 补充约 48 MB。包括 3.16M 主模型的第 38 轮权重、配置、验证与测试逐题预测，以及原报告核验需要的小规格模型归档预测。
- `--train` 补充约 65 MB 的原始 100,000 题训练集。
- `--check` 只核对本地内容，无需联网。全部选项同时使用时核对 46 份文件。哈希不同时应检查提交版本、换行符或下载完整性，也可以另指一个空目录。
- 如需完整研究记录，可另取[固定版本压缩包](https://github.com/Xhu666/dual-sigma-interleaved-generation/archive/397a556db8a7febe79e03d2b9d8937873bc4d061.zip)。手动解压时将路径参数替换为含第一层 simplex 的仓库根目录。

下表的路径相对于下载目录 `../project/simplex`。各训练目录均含 `config.json` 和 `train.jsonl`。

| 组别 | 参数量 | 模型权重 | 数据或结果 |
|---|---:|---|---|
| A 共享尺度 | 999,896 | [task4/shared/1m/last.pt](https://github.com/Xhu666/dual-sigma-interleaved-generation/blob/397a556db8a7febe79e03d2b9d8937873bc4d061/simplex/task4/shared/1m/last.pt) | 统一测试使用 data/short-test.jsonl |
| B 全离散 | 999,743 | [task4/discrete-5dp/1m/epoch-3.pt](https://github.com/Xhu666/dual-sigma-interleaved-generation/blob/397a556db8a7febe79e03d2b9d8937873bc4d061/simplex/task4/discrete-5dp/1m/epoch-3.pt) | 浮点数保留五位小数，预算 K 用整数 |
| C 双尺度 | 1,000,057 | [control-3epochs/1m/last.pt](https://github.com/Xhu666/dual-sigma-interleaved-generation/blob/397a556db8a7febe79e03d2b9d8937873bc4d061/simplex/control-3epochs/1m/last.pt) | 与 A 保持相同主干 |
| 任务二主模型 | 3,162,914 | [runs/3.16m/best.pt](https://github.com/Xhu666/dual-sigma-interleaved-generation/blob/397a556db8a7febe79e03d2b9d8937873bc4d061/simplex/runs/3.16m/best.pt) | [配置](https://github.com/Xhu666/dual-sigma-interleaved-generation/blob/397a556db8a7febe79e03d2b9d8937873bc4d061/simplex/runs/3.16m/config.json)及[归档测试预测](https://github.com/Xhu666/dual-sigma-interleaved-generation/blob/397a556db8a7febe79e03d2b9d8937873bc4d061/simplex/runs/3.16m/test/predictions.jsonl) |

## 2　生成数据并复核原报告

仍在提交包根目录执行。指定新的输出目录，保留原始评测文件。

```sh
python origin/generate.py ../project --out ../generated
```

原版 `simplex/data.py` 用固定随机种子采样前缀，再由 `simplex/solver.py` 求出轨迹，`simplex/checker.py` 逐步独立检查。脚本将三份重建的 JSONL 和 `checks.json` 写到输出目录。若第一步已加 `--train`，重建时将 11 万条轨迹逐项与归档数据比较，否则只比较验证集和测试集。加过 `--main` 后，还会核验六类注错及主模型归档的验证、测试预测。

| 划分 | 种子 | 题数 | 用途 |
|---|---:|---:|---|
| train | 43 | 100,000 | 学习参数及数值归一化 |
| validation | 44 | 5,000 | 主模型调度及选模 |
| test | 20261219 | 5,000 | 原复核集，归档旧名 fresh，曾用于选模后比较 |

每行含 `prefix_length=8` 和 `sequence`。前八个对象依次是起始符、a、b、三个二维点、阈值 ε 和最多更新次数 K。其后依次生成三个函数值、分支轨迹、RETURN、返回点、返回值和结束符。输入与参考数据按行号对齐，评测时每题只给模型前八个对象。

**跨平台核验。** 原仓库 `verify_report.py` 直接比较重建前缀中浮点数是否逐位相等。本次在训练集第 583 行遇到约 10⁻¹⁶ 的差异。`generate.py` 使用原独立检查器的绝对容差 10⁻¹⁰ 对照重建数值，仍严格核对离散符号、维数、长度和预算。全量比较的最大绝对差为 2.84×10⁻¹⁴。六类注错均在预期位置检出。复算主模型归档结果得到验证集 3,061 题、测试集 3,109 题联合成功。实际检查结果见本目录 `generation_check.json`。正式评测使用哈希核对过的原归档数据，与重建副本分开。

## 3　用原训练权重自由生成和评分

以下原项目命令均在第一层 simplex 目录内执行。每次评测使用新的输出目录。CPU 案例不需要 GPU。

```sh
cd ../project/simplex
python -m simplex.evaluate task4/shared/1m/last.pt --device cpu --split test --output work/test-A
python -m simplex.evaluate_discrete task4/discrete-5dp/1m/epoch-3.pt --device cpu --split test --output work/test-B
python -m simplex.evaluate control-3epochs/1m/last.pt --device cpu --split test --output work/test-C
```

每个目录保存逐题 `predictions.jsonl` 和汇总 `metrics.json`。B 用字符预测，恢复成对象后按原精度参考题评分。A、C 用投影均值回写。每一组的评分器均为 `simplex/scoring.py`，分母均为 5,000。读取 `free` 下的 `parseable`、`thresholds["0.1"]["both"]`、`legal` 和 `joint`。归档的 `task4/results.csv` 是原验证集记录，在合并测试表中仅提供历史训练时间。

使用第一步的 `--main` 后，可另外演示主模型第 45 题，运行主模型整批贪心测试，或指定种子在验证集上做随机采样。采样先抽取槽位，再从对应的条件高斯分布抽取数值。原有 3.16M 参数主模型的结果单列。

```sh
python demo.py
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split test --output work/test-main
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split validation --sample-seed 1001 --output work/sample-1001
```

## 4　可选的从头训练

补齐 `--train` 的原始数据后，仍在第一层 simplex 目录执行。前面展示的复评均直接加载小组已训练权重，以下命令仅说明如何重新训练。

```sh
python train_fixed.py 1m --shared --device cpu
python -m simplex.simplex_discrete 1m --device cpu
python train_fixed.py 1m --device cpu
python train.py --size 3.16m --device cpu
```

前三条分别训练 A、B、C，使用 3 轮、4,695 次更新，模型种子 46。A、C 读取归档训练集，B 由相同种子重建训练题。从头训练的权重分别写入 `work/shared/1m/last.pt`、`work/discrete-5dp/1m/epoch-3.pt`、`work/control-3epochs/1m/last.pt`。最后一条是任务二的独立训练流程，按验证损失调度并早停，选中权重位于 `work/3.16m/best.pt`。复评新训练的模型时替换第 3 节命令中的权重路径。

原三组 1M 模型用 Apple M5、MPS 和 PyTorch 2.13.0 训练。主模型训练配置记录了 RTX 3050 Laptop GPU 与 PyTorch 2.13.0+cu126。本次 CPU 复核使用 Python 3.12.16、PyTorch 2.16.0+cpu、NumPy 2.3.5、psutil 7.2.2。安装匹配的 PyTorch 后可将训练设备改为 cuda。跨平台重新训练的结果、耗时和早停轮次可能不同。
