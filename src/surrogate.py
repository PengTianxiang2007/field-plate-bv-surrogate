"""
场板结构击穿电压回归代理模型 —— 训练框架
输入: 6 维几何/掺杂参数 (L_FP, t_ox, N_n, drift_width, drift_depth, has_field_plate)
输出: 击穿电压 BV_TCAD_V (回归)
用法: 被 run_search.py 调用, 遍历超参组合
"""

import os
import time
import math
import csv
import json
import random
from dataclasses import dataclass, field, asdict
from itertools import product

import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------------------
# 全局配置: 路径常量 (本文件位于 src/ 下, 上级目录即项目根)
# ----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(ROOT, "models")
FIGURES_DIR = os.path.join(ROOT, "figures")

DATA_PATH = os.path.join(DATA_DIR, "field_plate_r10_all_3250_for_NN.csv")
FEATURE_COLS = ["L_FP", "t_ox", "N_n", "drift_width", "drift_depth", "has_field_plate"]
TARGET_COL = "BV_TCAD_V"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "elu": nn.ELU,
}


# ----------------------------------------------------------------------------
# 超参数配置
# ----------------------------------------------------------------------------
@dataclass
class Config:
    n_layers: int = 3            # 隐藏层层数
    hidden_units: int = 128      # 每层神经元数
    activation: str = "relu"     # 激活函数
    optimizer: str = "adam"      # 优化器
    lr: float = 1e-3             # 学习率
    weight_decay: float = 0.0    # L2 正则
    batch_size: int = 64         # -1 表示全量 batch
    dropout: float = 0.0         # dropout 比例
    scheduler: str = "none"      # none / cosine / plateau
    epochs: int = 200            # 最大 epoch
    patience: int = 40           # 早停耐心
    seed: int = 42
    log_n: bool = False          # 是否对 N_n 取 log10
    input_norm: str = "std"      # std / minmax


# ----------------------------------------------------------------------------
# 数据加载与归一化
# ----------------------------------------------------------------------------
def load_and_prepare(cfg: Config):
    """读取 CSV, 预处理, 划分 train/val/test, 返回 numpy 数组。"""
    rows = []
    with open(DATA_PATH) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    X = np.array([[float(r[c]) for c in FEATURE_COLS] for r in rows], dtype=np.float64)
    y = np.array([float(r[TARGET_COL]) for r in rows], dtype=np.float64)

    # 可选: 掺杂浓度取 log10
    if cfg.log_n:
        X[:, 2] = np.log10(X[:, 2])

    # 固定随机种子划分 (保证所有 config 可比)
    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(y))
    n = len(y)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]

    # 输入归一化 (只用 train 的统计量)
    if cfg.input_norm == "std":
        x_mean = X_tr.mean(axis=0)
        x_std = X_tr.std(axis=0)
        x_std[x_std == 0] = 1.0
        def norm_x(a):
            return (a - x_mean) / x_std
    else:  # minmax
        x_min = X_tr.min(axis=0)
        x_max = X_tr.max(axis=0)
        rng_mm = (x_max - x_min)
        rng_mm[rng_mm == 0] = 1.0
        def norm_x(a):
            return (a - x_min) / rng_mm

    # 输出标准化 (减均值除标准差, 回归标配)
    y_mean = y_tr.mean()
    y_std = y_tr.std()
    def norm_y(a):
        return (a - y_mean) / y_std

    X_tr, X_va, X_te = norm_x(X_tr), norm_x(X_va), norm_x(X_te)
    y_tr, y_va, y_te = norm_y(y_tr), norm_y(y_va), norm_y(y_te)

    return (X_tr.astype(np.float32), y_tr.astype(np.float32),
            X_va.astype(np.float32), y_va.astype(np.float32),
            X_te.astype(np.float32), y_te.astype(np.float32),
            y_mean, y_std)


# ----------------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_units, n_layers, activation, dropout):
        super().__init__()
        act_fn = ACTIVATIONS[activation]
        layers = []
        prev = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(prev, hidden_units))
            layers.append(act_fn())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = hidden_units
        layers.append(nn.Linear(prev, 1))  # 回归输出, 无激活
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_optimizer(name, params, lr, weight_decay):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    if name == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name}")


# ----------------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------------
def _rmse(a, b):
    return float(torch.sqrt(torch.mean((a - b) ** 2)).item())


def _mae(a, b):
    return float(torch.mean(torch.abs(a - b)).item())


def _r2(a, b):
    ss_res = torch.sum((a - b) ** 2)
    ss_tot = torch.sum((b - b.mean()) ** 2)
    return float((1 - ss_res / ss_tot).item())


@torch.no_grad()
def evaluate(model, Xt, yt, batch_size=8192):
    """在 GPU tensor 上评估 (Xt, yt 需预先搬到 GPU)。"""
    model.eval()
    preds = []
    for i in range(0, len(Xt), batch_size):
        preds.append(model(Xt[i:i + batch_size]))
    pred = torch.cat(preds)
    return _rmse(pred, yt), _mae(pred, yt), _r2(pred, yt)


# ----------------------------------------------------------------------------
# 单次训练
# ----------------------------------------------------------------------------
def train_one(cfg: Config, data=None, verbose=True):
    """训练一个 config, 返回结果 dict。data 可复用 (同一 seed 下共享划分)。"""
    if data is None:
        data = load_and_prepare(cfg)

    X_tr, y_tr, X_va, y_va, X_te, y_te, y_mean, y_std = data

    # 验证/测试集一次性搬到 GPU, 避免每个 epoch 重复传输
    Xv = torch.as_tensor(X_va, device=DEVICE)
    yv = torch.as_tensor(y_va, device=DEVICE)
    Xte = torch.as_tensor(X_te, device=DEVICE)
    yte = torch.as_tensor(y_te, device=DEVICE)

    # 固定种子
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    model = MLP(len(FEATURE_COLS), cfg.hidden_units, cfg.n_layers, cfg.activation, cfg.dropout).to(DEVICE)
    opt = build_optimizer(cfg.optimizer, model.parameters(), cfg.lr, cfg.weight_decay)

    # 训练集一次性搬到 GPU 常驻, 手动打乱切片 (去掉 DataLoader 开销)
    Xtr = torch.as_tensor(X_tr, device=DEVICE)
    ytr = torch.as_tensor(y_tr, device=DEVICE)
    n_tr = len(Xtr)
    batch_size = n_tr if cfg.batch_size <= 0 else cfg.batch_size

    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    elif cfg.scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=cfg.patience // 2, factor=0.5)
    else:
        sched = None

    loss_fn = nn.MSELoss()
    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = None
    min_train_loss = float("inf")
    bad_epochs = 0

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        train_losses = []
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        avg_train = float(np.mean(train_losses))
        min_train_loss = min(min_train_loss, avg_train)

        # 验证
        val_rmse, _, _ = evaluate(model, Xv, yv)

        if sched is not None:
            if cfg.scheduler == "plateau":
                sched.step(val_rmse)
            else:
                sched.step()

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        # 实时反馈: 每隔若干 epoch 打印一次
        if verbose and (epoch % 50 == 0 or epoch == 1):
            print(f"    [epoch {epoch:4d}] train={avg_train:.5f} val_rmse={val_rmse:.5f} "
                  f"best={best_val_rmse:.5f}@{best_epoch}", flush=True)

        if bad_epochs >= cfg.patience:
            if verbose:
                print(f"    early stop @ epoch {epoch} (best {best_epoch})")
            break

    # 用最优 epoch 的状态评估
    model.load_state_dict(best_state)
    val_rmse, val_mae, val_r2 = evaluate(model, Xv, yv)
    te_rmse, te_mae, te_r2 = evaluate(model, Xte, yte)

    # 转换回物理量纲 (V)
    return {
        "val_rmse_v": val_rmse * y_std,
        "test_rmse_v": te_rmse * y_std,
        "test_mae_v": te_mae * y_std,
        "test_r2": te_r2,
        "val_r2": val_r2,
        "train_rmse_v": math.sqrt(min_train_loss) * y_std,
        "best_epoch": best_epoch,
        "duration_s": round(time.time() - t0, 2),
    }


# ----------------------------------------------------------------------------
# 结果写出
# ----------------------------------------------------------------------------
def write_results(csv_path, cfg: Config, res: dict):
    """把一次训练结果追加到 CSV (崩溃安全)。"""
    row = asdict(cfg)
    row.update(res)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def print_best(csv_path):
    """打印当前排行榜前 5。"""
    if not os.path.exists(csv_path):
        return
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        return
    rows.sort(key=lambda r: float(r["val_rmse_v"]))
    print("  ===== 当前 Top5 (按 val_rmse_v) =====")
    for i, r in enumerate(rows[:5]):
        print(f"    #{i+1} val={float(r['val_rmse_v']):.4f}V test={float(r['test_rmse_v']):.4f}V "
              f"R2={float(r['test_r2']):.4f} | {r['n_layers']}L x {r['hidden_units']} "
              f"{r['activation']} {r['optimizer']} lr={r['lr']} bs={r['batch_size']}")
