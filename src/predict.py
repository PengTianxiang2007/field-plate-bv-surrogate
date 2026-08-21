"""
推理示例: 用训练好的冠军模型预测击穿电压 BV。

用法:
    cd src
    python predict.py                # 用数据里的前 3 个样本做演示(打印真实值 vs 预测值)

也可作为模块导入, 调用 predict_one():
    from predict import predict_one
    bv = predict_one([11.5, 1.25, 4e14, 150, 40, 1])
"""

import os
import csv
import json

import numpy as np
import torch

from surrogate import (Config, MLP, FEATURE_COLS, TARGET_COL,
                       DATA_PATH, DEVICE, RESULTS_DIR, MODELS_DIR)


def load_model():
    """加载冠军模型 + 其超参配置。"""
    with open(os.path.join(RESULTS_DIR, "best_config.json")) as f:
        cfg = Config(**json.load(f))
    model = MLP(len(FEATURE_COLS), cfg.hidden_units, cfg.n_layers,
                cfg.activation, cfg.dropout).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "best_model.pt"),
                                     map_location=DEVICE))
    model.eval()
    return cfg, model


def get_scalers(cfg):
    """复算训练时的归一化统计量 (必须与 load_and_prepare 完全一致)。"""
    rows = []
    with open(DATA_PATH) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    X = np.array([[float(r[c]) for c in FEATURE_COLS] for r in rows], dtype=np.float64)
    y = np.array([float(r[TARGET_COL]) for r in rows], dtype=np.float64)
    if cfg.log_n:
        X[:, 2] = np.log10(X[:, 2])
    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(y))
    tr = idx[:int(len(y) * 0.8)]
    X_tr, y_tr = X[tr], y[tr]
    if cfg.input_norm == "std":
        x_mean, x_std = X_tr.mean(0), X_tr.std(0)
    else:
        x_min, x_max = X_tr.min(0), X_tr.max(0)
        x_mean, x_std = x_min, (x_max - x_min)
    x_std[x_std == 0] = 1.0
    return x_mean, x_std, y_tr.mean(), y_tr.std()


def predict_one(x, cfg=None, model=None, scalers=None):
    """输入 6 维特征 [L_FP, t_ox, N_n, drift_width, drift_depth, has_field_plate],
    返回预测的击穿电压 (V)。"""
    if cfg is None or model is None:
        cfg, model = load_model()
    if scalers is None:
        scalers = get_scalers(cfg)
    x_mean, x_std, y_mean, y_std = scalers

    x = np.asarray(x, dtype=np.float64).copy()
    if cfg.log_n:
        x[2] = np.log10(x[2])
    x_norm = (x - x_mean) / x_std
    with torch.no_grad():
        y_norm = model(torch.as_tensor(x_norm.astype(np.float32),
                                       device=DEVICE).unsqueeze(0)).item()
    return float(y_norm * y_std + y_mean)


def main():
    cfg, model = load_model()
    scalers = get_scalers(cfg)

    # 取数据里的前 3 个样本做演示
    rows = []
    with open(DATA_PATH) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    print(f"模型: {cfg.n_layers}层 × {cfg.hidden_units}神经元, {cfg.activation}, {cfg.optimizer}")
    print(f"{'case_id':<12} {'真实BV(V)':>10} {'预测BV(V)':>10} {'误差(V)':>10}")
    print("-" * 46)
    for r in rows[:3]:
        x = [float(r[c]) for c in FEATURE_COLS]
        true_bv = float(r[TARGET_COL])
        pred_bv = predict_one(x, cfg, model, scalers)
        print(f"{r['case_id']:<12} {true_bv:>10.2f} {pred_bv:>10.2f} {pred_bv - true_bv:>+10.2f}")


if __name__ == "__main__":
    main()
