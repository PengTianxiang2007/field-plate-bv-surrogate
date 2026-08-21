"""
最终评估: 选出全局最优 config -> 长 epoch 重训 -> 保存权重 -> 5折交叉验证 -> 画图
用法: python evaluate_best.py
产出: best_model.pt, best_config.json, summary.txt, loss_curve.png, parity_plot.png, residual_plot.png
"""

import os
import csv
import json
import math

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from surrogate import (Config, MLP, build_optimizer, evaluate, load_and_prepare,
                       FEATURE_COLS, TARGET_COL, DATA_PATH, DEVICE,
                       RESULTS_DIR, MODELS_DIR, FIGURES_DIR)

# RESULT_KEYS 定义 (与 run_search 保持一致)
RESULT_KEYS = {"val_rmse_v", "test_rmse_v", "test_mae_v", "test_r2", "val_r2",
               "train_rmse_v", "best_epoch", "duration_s"}


def load_all_results():
    rows = []
    for name in ("results_a.csv", "results_b.csv", "results_c.csv",
                 "results_fast1.csv", "results_fast2.csv"):
        p = os.path.join(RESULTS_DIR, name)
        if os.path.exists(p):
            rows += list(csv.DictReader(open(p)))
    return rows


def row_to_cfg(r):
    d = {}
    defaults = Config()
    for k, v in r.items():
        if k in RESULT_KEYS:
            continue
        default = getattr(defaults, k)
        if isinstance(default, bool):
            d[k] = v.lower() in ("true", "1", "yes")
        elif isinstance(default, int):
            d[k] = int(float(v))
        elif isinstance(default, float):
            d[k] = float(v)
        else:
            d[k] = v
    return Config(**d)


def rank_configs():
    rows = load_all_results()
    seen, uniq = set(), []
    for r in rows:
        sig = tuple(sorted((k, r[k]) for k in r if k not in RESULT_KEYS))
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(r)
    uniq.sort(key=lambda r: float(r["val_rmse_v"]))
    return uniq


# ----------------------------------------------------------------------------
# 长 epoch 重训冠军, 记录 loss 曲线
# ----------------------------------------------------------------------------
def final_train(cfg, epochs=800, patience=100):
    data = load_and_prepare(cfg)
    X_tr, y_tr, X_va, y_va, X_te, y_te, y_mean, y_std = data

    Xv = torch.as_tensor(X_va, device=DEVICE)
    yv = torch.as_tensor(y_va, device=DEVICE)
    Xte = torch.as_tensor(X_te, device=DEVICE)
    yte = torch.as_tensor(y_te, device=DEVICE)
    Xtr = torch.as_tensor(X_tr, device=DEVICE)
    ytr = torch.as_tensor(y_tr, device=DEVICE)
    n_tr = len(Xtr)
    batch_size = n_tr if cfg.batch_size <= 0 else cfg.batch_size

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    model = MLP(len(FEATURE_COLS), cfg.hidden_units, cfg.n_layers, cfg.activation, cfg.dropout).to(DEVICE)
    opt = build_optimizer(cfg.optimizer, model.parameters(), cfg.lr, cfg.weight_decay)
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    elif cfg.scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=patience // 2, factor=0.5)
    else:
        sched = None

    loss_fn = nn.MSELoss()
    history = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        losses = []
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        tr = float(np.mean(losses))
        val_rmse, _, _ = evaluate(model, Xv, yv)
        history["train"].append(math.sqrt(tr) * y_std)   # 转回 V
        history["val"].append(val_rmse * y_std)

        if sched is not None:
            if cfg.scheduler == "plateau":
                sched.step(val_rmse)
            else:
                sched.step()

        if val_rmse < best_val:
            best_val = val_rmse
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    val_rmse, val_mae, val_r2 = evaluate(model, Xv, yv)
    te_rmse, te_mae, te_r2 = evaluate(model, Xte, yte)

    # 预测值 (反标准化) 用于画图
    model.eval()
    with torch.no_grad():
        pred_te = model(Xte).cpu().numpy() * y_std + y_mean
        true_te = yte.cpu().numpy() * y_std + y_mean

    return {
        "model": model,
        "val_rmse_v": val_rmse * y_std, "val_mae_v": val_mae * y_std,
        "test_rmse_v": te_rmse * y_std, "test_mae_v": te_mae * y_std, "test_r2": te_r2,
        "best_epoch": best_epoch,
        "history": history,
        "pred_te": pred_te, "true_te": true_te,
        "y_mean": y_mean, "y_std": y_std,
    }


# ----------------------------------------------------------------------------
# 5 折交叉验证 (更稳的误差估计)
# ----------------------------------------------------------------------------
def cross_validate(cfg, k=5, epochs=400, patience=60):
    """对训练集做 k 折, 报告 held-out 折上的 RMSE (V)。"""
    import random
    raw = load_and_prepare(cfg)
    # 重新读原始数据做 k 折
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
    folds = np.array_split(idx, k)
    scores = []

    for fi in range(k):
        te_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != fi])
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        # 归一化
        if cfg.input_norm == "std":
            m, s = X_tr.mean(0), X_tr.std(0); s[s == 0] = 1.0
        else:
            m, s = X_tr.min(0), (X_tr.max(0) - X_tr.min(0)); s[s == 0] = 1.0
        X_tr, X_te = (X_tr - m) / s, (X_te - m) / s
        ym, ys = y_tr.mean(), y_tr.std()
        y_tr, y_te = (y_tr - ym) / ys, (y_te - ym) / ys

        Xtr = torch.as_tensor(X_tr.astype(np.float32), device=DEVICE)
        ytr = torch.as_tensor(y_tr.astype(np.float32), device=DEVICE)
        Xte = torch.as_tensor(X_te.astype(np.float32), device=DEVICE)
        yte = torch.as_tensor(y_te.astype(np.float32), device=DEVICE)
        n_tr = len(Xtr)
        bs = n_tr if cfg.batch_size <= 0 else cfg.batch_size

        torch.manual_seed(cfg.seed)
        model = MLP(len(FEATURE_COLS), cfg.hidden_units, cfg.n_layers, cfg.activation, cfg.dropout).to(DEVICE)
        opt = build_optimizer(cfg.optimizer, model.parameters(), cfg.lr, cfg.weight_decay)
        loss_fn = nn.MSELoss()
        best = float("inf")
        bad = 0
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=DEVICE)
            for i in range(0, n_tr, bs):
                idx_ = perm[i:i + bs]
                opt.zero_grad()
                loss = loss_fn(model(Xtr[idx_]), ytr[idx_])
                loss.backward()
                opt.step()
            v_rmse, _, _ = evaluate(model, Xte, yte)
            if v_rmse < best:
                best = v_rmse; bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        scores.append(best * ys)
        print(f"    fold {fi+1}/{k}: RMSE={scores[-1]:.3f}V")
    scores = np.array(scores)
    return float(scores.mean()), float(scores.std())


# ----------------------------------------------------------------------------
# 画图
# ----------------------------------------------------------------------------
def make_plots(res, cfg, out_dir=FIGURES_DIR):
    hist = res["history"]
    # 1) loss 曲线
    plt.figure(figsize=(6, 4))
    plt.plot(hist["train"], label="train RMSE (V)", lw=1.5)
    plt.plot(hist["val"], label="val RMSE (V)", lw=1.5)
    plt.xlabel("epoch"); plt.ylabel("RMSE (V)")
    plt.title("Loss curve"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=130); plt.close()

    # 2) parity plot (预测 vs 真实)
    pred, true = res["pred_te"], res["true_te"]
    plt.figure(figsize=(6, 6))
    plt.scatter(true, pred, s=18, alpha=0.7)
    lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="ideal")
    plt.xlabel("true BV (V)"); plt.ylabel("predicted BV (V)")
    plt.title(f"Parity plot (test, R²={res['test_r2']:.4f})")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "parity_plot.png"), dpi=130); plt.close()

    # 3) 残差图
    resid = pred - true
    plt.figure(figsize=(6, 4))
    plt.scatter(true, resid, s=18, alpha=0.7)
    plt.axhline(0, color="r", ls="--", lw=1.5)
    plt.xlabel("true BV (V)"); plt.ylabel("residual (V)")
    plt.title("Residual plot (test)")
    plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "residual_plot.png"), dpi=130); plt.close()


# ----------------------------------------------------------------------------
def main():
    uniq = rank_configs()
    print(f"共 {len(uniq)} 个去重后的 config")
    top3 = uniq[:3]
    summary_lines = []

    # 冠军: 长 epoch 重训 + 保存
    champion = row_to_cfg(top3[0])
    print(f"\n=== 冠军 config: {champion.__dict__} ===")
    res = final_train(champion, epochs=800, patience=120)
    print(f"  冠军最终: test RMSE={res['test_rmse_v']:.4f}V, MAE={res['test_mae_v']:.4f}V, "
          f"R²={res['test_r2']:.4f}, best_epoch={res['best_epoch']}")
    torch.save(res["model"].state_dict(), os.path.join(MODELS_DIR, "best_model.pt"))
    with open(os.path.join(RESULTS_DIR, "best_config.json"), "w") as f:
        json.dump(champion.__dict__, f, indent=2)
    make_plots(res, champion)
    summary_lines.append(
        f"冠军 DNN: {champion.n_layers}层 × {champion.hidden_units}神经元, 激活 {champion.activation}, "
        f"优化器 {champion.optimizer}(lr={champion.lr}), batch={champion.batch_size}")
    summary_lines.append(f"冠军测试集: RMSE={res['test_rmse_v']:.4f}V, MAE={res['test_mae_v']:.4f}V, R²={res['test_r2']:.4f}")
    summary_lines.append(f"冠军最优 epoch={res['best_epoch']}")

    # top3 的 5 折 CV
    summary_lines.append("\n=== 5 折交叉验证 (RMSE, V) ===")
    for i, r in enumerate(top3):
        cfg = row_to_cfg(r)
        mean, std = cross_validate(cfg, k=5, epochs=400, patience=60)
        line = f"  Top{i+1} ({cfg.n_layers}L x {cfg.hidden_units} {cfg.activation}/{cfg.optimizer}): "
        line += f"CV RMSE = {mean:.3f} ± {std:.3f} V"
        print(line)
        summary_lines.append(line)

    with open(os.path.join(RESULTS_DIR, "summary.txt"), "w") as f:
        f.write("\n".join(summary_lines))
    print("\n=== 汇总写入 summary.txt ===")


if __name__ == "__main__":
    main()
