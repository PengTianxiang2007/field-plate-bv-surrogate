# 功率半导体场板结构电学性能研究 —— DNN 代理模型（AI for Science）

> 用深度神经网络（DNN / 多层感知机 MLP）**替代 TCAD 器件仿真**，直接由几何与掺杂参数预测功率器件的击穿电压。
>
> 核心成果：一个 **4 层 × 128 神经元（GELU 激活）** 的 DNN，在 325 个从未见过的测试样本上达到
> **R² = 0.9968、平均误差 ≈ 0.94 V、均方根误差 RMSE ≈ 2.29 V**（击穿电压量程 63~267 V），
> 相对误差 < 1%，精度已接近 TCAD 仿真自身的数值噪声水平。

---

## 目录

1. [项目背景](#1-项目背景)
2. [数据说明](#2-数据说明)
3. [方法](#3-方法)
4. [实验结果](#4-实验结果)
5. [仓库结构](#5-仓库结构)
6. [环境配置](#6-环境配置)
7. [快速开始](#7-快速开始)
8. [代码模块详解](#8-代码模块详解)
9. [完整复现流程](#9-完整复现流程)
10. [如何用模型做预测](#10-如何用模型做预测)
11. [图表解读](#11-图表解读)
12. [常见问题 FAQ](#12-常见问题-faq)
13. [结论与展望](#13-结论与展望)

---

## 1. 项目背景

### 1.1 物理背景：场板结构

在功率半导体器件（如功率 MOSFET、IGBT、二极管）中，**击穿电压（Breakdown Voltage, BV）** 是最关键的指标之一——它决定了器件能承受多高的反向电压而不被击穿。

**场板（Field Plate, FP）** 是一种常用的终端结构：在器件表面覆盖一层金属板，通过改变电场分布来抑制结边缘的电场集中，从而提高击穿电压。场板的效果强烈依赖于一系列几何与掺杂参数：

| 参数 | 含义 |
|---|---|
| 场板长度 `L_FP` | 场板覆盖的长度 |
| 场板下氧化层厚度 `t_ox` | 场板与半导体之间的氧化层厚度 |
| 漂移区长度 `drift_width` | 漂移区的横向尺寸 |
| 漂移区掺杂浓度 `N_n` | 漂移区（n 型）掺杂浓度 |
| 器件总厚度 `drift_depth` | 器件的总厚度 |
| 是否含场板 `has_field_plate` | 0 / 1 |

### 1.2 为什么用神经网络（AI for Science）

传统上，得到一组参数对应的击穿电压需要跑一次 **TCAD（Technology Computer-Aided Design）数值仿真**，求解泊松方程和载流子连续性方程。单次仿真往往需要几分钟到几十分钟，而一个参数扫描需要成百上千次仿真。

本项目思路：**先用 TCAD 批量生成（参数 → 击穿电压）的数据集，再训练一个神经网络去"记住"这个映射关系**。训练完成后，给定任意一组参数，神经网络在微秒级内就能给出击穿电压预测，从而**替代昂贵的仿真**，用于快速设计空间探索和优化。

这就是 **AI for Science（AI4S）** 中典型的"**代理模型 / 替代模型（surrogate model）**"思路：用机器学习近似一个物理求解器。

---

## 2. 数据说明

### 2.1 数据文件

- 路径：`data/field_plate_r10_all_3250_for_NN.csv`
- 样本数：**3250 条**
- 格式：CSV，第一行为表头

### 2.2 字段说明

| 列名 | 类型 | 物理含义 | 数值范围 | 备注 |
|---|---|---|---|---|
| `case_id` | 字符串 | 样例编号 | `R10A-0001` ~ `R10A-3250` | 非特征，训练时丢弃 |
| `has_field_plate` | 0/1 | 是否含场板 | 0 或 1（96% 为 1） | 输入特征 |
| `L_FP` | 浮点 | 场板长度 | 0 ~ 15 | 输入特征 |
| `t_ox` | 浮点 | 场板下氧化层厚度 | 0 ~ 1.25 | 输入特征 |
| `N_n` | 浮点 | 漂移区掺杂浓度 | 3×10¹⁴ ~ 1×10¹⁵ cm⁻³ | 输入特征 |
| `drift_width` | 浮点 | 漂移区长度 | 50 ~ 150 | 输入特征 |
| `drift_depth` | 浮点 | 器件总厚度 | 10 ~ 40 | 输入特征 |
| `BV_TCAD_V` | 浮点 | **击穿电压（TCAD 仿真结果）** | 63.15 ~ 266.7 V | **输出目标（标签）** |

> 注：几何量（`L_FP`、`t_ox`、`drift_width`、`drift_depth`）单位为微米（µm）量级，掺杂浓度 `N_n` 单位为 cm⁻³，这是功率器件典型的尺度。具体单位以仿真设置为准。

### 2.3 输入 / 输出定义

- **输入 X（6 维）**：`[L_FP, t_ox, N_n, drift_width, drift_depth, has_field_plate]`
- **输出 y（1 维）**：`BV_TCAD_V`（击穿电压，单位 V）

这是一个**回归问题**，不是分类问题。

---

## 3. 方法

### 3.1 模型：DNN / MLP

一个标准的前馈全连接网络（多层感知机）：

```
输入层 (6 维)
  → 全连接层 (128) → GELU 激活
  → 全连接层 (128) → GELU 激活
  → 全连接层 (128) → GELU 激活
  → 全连接层 (128) → GELU 激活
  → 输出层 (1 维, 无激活)   # 回归输出
```

- 损失函数：**均方误差 MSE（Mean Squared Error）**
- 优化器：**NAdam**（学习率 1×10⁻³）
- 训练批量：**batch size = 64**
- 早停（Early Stopping）：验证集 RMSE 连续 40 个 epoch 不下降即停止

### 3.2 数据预处理

- **丢弃** `case_id`。
- **输入归一化**：对每个特征做标准化 `(x - mean) / std`，统计量只用训练集计算（防止信息泄漏）。
- **输出归一化**：击穿电压也做标准化 `(y - mean) / std`，预测时再反变换回物理量（V）。

> 为什么必须归一化？因为各输入量纲差异极大（掺杂浓度 10¹⁴ ~ 10¹⁵，几何量 0 ~ 150），不归一化会导致训练不稳定、收敛慢。

### 3.3 数据划分

固定随机种子 `seed = 42`，把 3250 条数据划分为：

| 用途 | 样本数 | 比例 |
|---|---|---|
| 训练集（训练权重） | 2600 | 80% |
| 验证集（早停 / 选超参） | 325 | 10% |
| 测试集（最终打分，全程未参与训练） | 325 | 10% |

### 3.4 评估指标

- **RMSE**（均方根误差）：`√(平均(预测-真实)²)`，单位 V，对大的离群误差敏感。
- **MAE**（平均绝对误差）：`平均|预测-真实|`，单位 V，更直观的"平均错多少"。
- **R²**（决定系数）：模型解释了数据方差的比例，越接近 1 越好。

### 3.5 超参数搜索策略

采用"**分阶段暴力搜索**"：先粗扫架构，再精扫优化器与学习率。

1. **阶段 A（架构粗扫）**：遍历 隐藏层数 × 神经元数 × 激活函数 × batch size，锁定最优架构。
2. **阶段 B（优化器/学习率精扫）**：固定 A 的最优架构，遍历 优化器 × 学习率 × 正则 × 调度器。
3. **聚焦快速搜索**（`search_fast.py`）：在真正有希望的区间内做更精细的搜索，避免在明显较差的组合（如 batch=16、全量 batch）上浪费时间。

最终共评估 **189 组**超参组合，结果写入 `results/*.csv`。

---

## 4. 实验结果

### 4.1 冠军模型

| 项目 | 取值 |
|---|---|
| 隐藏层数 | 4 |
| 每层神经元 | 128 |
| 激活函数 | GELU |
| 优化器 | NAdam（lr=1×10⁻³） |
| batch size | 64 |
| 最优 epoch | 240 |

### 4.2 测试集指标（325 个未参与训练的样本）

| 指标 | 数值 |
|---|---|
| RMSE | **2.286 V** |
| MAE | **0.941 V** |
| R² | **0.9968** |

### 4.3 5 折交叉验证（更稳健的误差估计）

| 配置 | CV RMSE |
|---|---|
| 4×128 GELU / NAdam | **1.929 ± 0.195 V** |
| 4×128 GELU / Adam | 1.956 ± 0.292 V |
| 4×128 GELU / AdamW | 1.956 ± 0.292 V |

### 4.4 误差的直观含义

击穿电压范围 63~267 V、均值约 126 V。因此：

- 平均误差 **0.94 V ≈ 均值的 0.75%**；
- RMSE **2.29 V ≈ 均值的 1.8% / 满量程的 1.1%**。

打个比方：预测一个标称 126 V 的器件，网络给出的值绝大多数落在 **125~127 V** 之间。这个精度已经**贴近 TCAD 仿真自身的数值噪声（通常 1~3%）**，意味着神经网络不是在"接近仿真"，而是"复刻了仿真的精度"。

### 4.5 一个重要观察：最优解是一个"平台"

Top 配置全部是 **"4 层 × 128 神经元 + GELU"**，而优化器 Adam / NAdam / AdamW 之间 RMSE 只差 0.05 V 量级。这说明：

> 对这个光滑的物理映射，**网络结构不是瓶颈**；误差下界由数据量和仿真噪声决定。继续加大网络或换优化器，只能再抠出零点几伏。

---

## 5. 仓库结构

```
field_plate_bv_nn/             # 项目根目录 (位于 gpufree-data/ 下)
├── README.md                  # 本文件
├── requirements.txt           # Python 依赖
├── .gitignore
├── data/
│   └── field_plate_r10_all_3250_for_NN.csv   # 训练数据 (3250 条)
├── src/
│   ├── surrogate.py           # 核心框架: 数据加载/归一化/MLP/训练/评估
│   ├── run_search.py          # 三阶段全网格搜索驱动器 (A/B/C)
│   ├── search_fast.py         # 聚焦快速搜索 (Phase1/Phase2)
│   ├── evaluate_best.py       # 最终评估: 冠军重训 + 5折CV + 画图
│   └── predict.py             # 推理: 用冠军模型预测击穿电压
├── results/
│   ├── results_a.csv          # 阶段A 搜索结果
│   ├── results_fast1.csv      # 聚焦搜索 Phase1 结果
│   ├── results_fast2.csv      # 聚焦搜索 Phase2 结果
│   ├── best_config.json       # 冠军模型超参配置
│   └── summary.txt            # 最终指标汇总
├── models/
│   └── best_model.pt          # 冠军模型权重 (PyTorch state_dict)
└── figures/
    ├── loss_curve.png         # 训练/验证 loss 曲线
    ├── parity_plot.png        # 预测 vs 真实 散点图
    └── residual_plot.png      # 残差图
```

---

## 6. 环境配置

### 6.1 依赖

- Python ≥ 3.9（本项目在 Python 3.10 上开发）
- 核心依赖：`torch`、`numpy`、`matplotlib`

### 6.2 安装

```bash
pip install -r requirements.txt
```

> **GPU 注意**：`requirements.txt` 里的 `torch` 会默认装 CUDA 版。如果机器没有 NVIDIA GPU，改用：
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```
> 代码会自动检测设备：`DEVICE = "cuda" if torch.cuda.is_available() else "cpu"`，有 GPU 自动用 GPU，没有则回退 CPU。

### 6.3 验证环境

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 7. 快速开始

所有命令都在 **`src/` 目录**下运行。

### 7.1 训练一个单模型（最小示例）

```bash
cd src
python -c "
from surrogate import Config, train_one
cfg = Config(n_layers=4, hidden_units=128, activation='gelu',
             optimizer='nadam', lr=1e-3, batch_size=64, epochs=200)
res = train_one(cfg)
print(res)   # 打印 test RMSE / MAE / R² 等指标
"
```

### 7.2 直接加载训练好的冠军模型做预测

```bash
cd src
python predict.py
```

输出示例：

```
模型: 4层 × 128神经元, gelu, nadam
case_id         真实BV(V)    预测BV(V)      误差(V)
----------------------------------------------
R10A-0001        157.92     157.94      +0.01
R10A-0002        124.92     125.13      +0.21
R10A-0003        182.04     181.61      -0.43
```

### 7.3 重新跑超参搜索（可选，耗时）

```bash
cd src
python run_search.py --stage A   # 架构粗扫
python run_search.py --stage B   # 优化器/学习率精扫
python search_fast.py            # 聚焦快速搜索 (推荐)
python evaluate_best.py          # 选出冠军 + 5折CV + 画图
```

---

## 8. 代码模块详解

### 8.1 `surrogate.py` —— 核心框架

被其余脚本复用，包含：

| 对象 | 说明 |
|---|---|
| `Config` | 超参 dataclass，含 `n_layers`、`hidden_units`、`activation`、`optimizer`、`lr`、`weight_decay`、`batch_size`、`dropout`、`scheduler`、`epochs`、`patience`、`seed`、`log_n`、`input_norm` |
| `load_and_prepare(cfg)` | 读 CSV → 归一化 → 划分 train/val/test → 返回 numpy 数组 |
| `MLP` | 多层感知机模型（PyTorch `nn.Module`） |
| `build_optimizer(name, ...)` | 按名字构造 Adam/AdamW/SGD/RMSprop/NAdam 优化器 |
| `evaluate(model, Xt, yt)` | 在 GPU tensor 上算 RMSE/MAE/R² |
| `train_one(cfg, data=None)` | 训练单个配置，带早停 + 实时打印，返回指标 dict |
| `write_results(csv_path, cfg, res)` | 把结果追加写入 CSV（崩溃安全） |
| `print_best(csv_path)` | 打印当前排行榜前 5 |

### 8.2 `run_search.py` —— 三阶段全网格搜索

```bash
python run_search.py --stage A  # 架构粗扫 (层数×宽度×激活×batch)
python run_search.py --stage B  # 优化器/学习率精扫 (读 A 的最优架构)
python run_search.py --stage C  # top-10 × 5 seeds + 归一化消融
```

- `run_grid()` 支持**断点续跑**：已完成的配置会自动跳过，中断后重跑不重复计算。
- 结果增量写入 `results/results_*.csv`。

### 8.3 `search_fast.py` —— 聚焦快速搜索（推荐）

在真正有希望的区间内精扫，避免在 batch=16、全量 batch 等明显较差的档上浪费时间。

- Phase1：架构（层数/宽度/激活/batch），固定 Adam。
- Phase2：优化器/学习率/正则/调度器，固定 Phase1 最优架构。

### 8.4 `evaluate_best.py` —— 最终评估

1. 汇总所有结果，去重后按验证集 RMSE 排名；
2. 冠军配置**长 epoch 重训**（800 epoch），保存权重 `models/best_model.pt` 和配置 `results/best_config.json`；
3. 对 Top-3 配置做 **5 折交叉验证**；
4. 生成三张图到 `figures/`，写 `results/summary.txt`。

### 8.5 `predict.py` —— 推理

加载冠军模型 + 复算归一化统计量，给定 6 维输入预测击穿电压。可作为脚本运行，也可 `from predict import predict_one` 复用。

---

## 9. 完整复现流程

从零复现全部结果的步骤：

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. (可选) 重新跑搜索 —— 得到 results/*.csv
cd src
python run_search.py --stage A
python run_search.py --stage B
python search_fast.py

# 3. 最终评估 —— 得到 models/best_model.pt + figures/*.png + results/summary.txt
python evaluate_best.py

# 4. 验证推理
python predict.py
```

> 因为结果 CSV 已随仓库提供，第 2 步可以跳过，直接跑第 3 步即可复现冠军模型与图表。

---

## 10. 如何用模型做预测

```python
import sys
sys.path.append("src")
from predict import predict_one

# 输入顺序: [L_FP, t_ox, N_n, drift_width, drift_depth, has_field_plate]
bv = predict_one([11.5, 1.25, 4e14, 150, 40, 1])
print(f"预测击穿电压 = {bv:.2f} V")
```

或者命令行方式：

```bash
cd src && python predict.py
```

---

## 11. 图表解读

| 图 | 怎么看 |
|---|---|
| `figures/loss_curve.png` | 训练/验证 RMSE 随 epoch 下降。两条线都降到 ~2 V 且不背离，说明没有明显过拟合。 |
| `figures/parity_plot.png` | 横轴真实 BV、纵轴预测 BV。325 个点几乎贴在 45° 对角线上 → 预测准确；离对角线远的点是少数极端结构。 |
| `figures/residual_plot.png` | 残差（预测-真实）随真实值的分布。残差集中在 0 附近、无明显趋势 → 误差是随机噪声而非系统性偏差。 |

---

## 12. 常见问题 FAQ

**Q1：为什么输出是击穿电压，而不是别的？**
数据里 `BV_TCAD_V` 是唯一由 TCAD 仿真算出的电学性能量，也是场板结构研究最关心的指标，因此作为回归目标。

**Q2：为什么输入要归一化？**
各特征量纲差 14 个数量级（掺杂浓度 10¹⁴ 对比几何量 10⁰），不归一化会训练不稳。输出标准化是回归任务的常规做法。

**Q3：训练/验证/测试集为什么要分开？**
训练集更新权重，验证集做早停和选超参，测试集只在最后打分。测试集全程不参与训练，才能给出"泛化到新数据"的诚实估计。

**Q4：R² = 0.997 会不会是过拟合？**
不会。0.997 是在**从未参与训练的测试集**上算的；5 折交叉验证（RMSE 1.93V）也印证了模型泛化良好。而且允许小规模过拟合时，训练集 RMSE 可以压到更低，测试集仍稳定，说明没有灾难性过拟合。

**Q5：模型能替代 TCAD 吗？能到什么程度？**
在本数据集覆盖的参数范围内（见第 2 节数值范围），平均误差 < 1 V，已接近仿真噪声。但它是**插值**模型——对远超训练范围的外推参数，精度没有保证。

**Q6：能不能进一步降低误差？**
空间不大。剩余误差主要来自数据本身（TCAD 数值噪声 + 有限样本量）。想再降，通常要靠**增加训练数据量**而非调网络。

---

## 13. 结论与展望

### 结论

1. 一个结构简单的 DNN（4×128，GELU）即可高精度拟合"几何/掺杂参数 → 击穿电压"的映射，测试集 R² ≈ 0.997、平均误差 < 1 V。
2. 最优网络结构收敛于一个平台，说明该物理关系光滑、易学，误差下界由数据质量决定。
3. 该代理模型在微秒级给出预测，可用于快速设计空间探索，替代昂贵的 TCAD 参数扫描。

### 展望

- **数据增强**：采集更多/更密的参数组合，尤其在高击穿电压的极端区域加密采样。
- **特征工程**：可尝试对掺杂浓度取对数（`log10(N_n)`，代码中已留 `log_n` 开关）、加入交互项等。
- **主动学习**：让模型主动指出"最不确定"的参数区域，再用 TCAD 补充仿真，用最少仿真达到最高精度。
- **物理约束**：把已知的物理规律（如击穿电压随漂移区厚度单调增）作为约束加入训练，提升外推可靠性。
- **模型扩展**：从单个输出（击穿电压）扩展到多个电学指标（导通电阻、阈值电压等）的多任务预测。

---

*本项目为大一新生"AI for Science"课程项目，旨在展示"用神经网络替代仿真"的完整流程：数据 → 训练 → 搜索 → 评估 → 部署。*
