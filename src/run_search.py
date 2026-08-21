"""
超参暴力搜索驱动器
用法:
  python run_search.py --stage A   # 架构粗扫 (720 组)
  python run_search.py --stage B   # 优化器/学习率精扫 (~1260 组)
  python run_search.py --stage C   # 精调 + 稳定性验证
"""

import os
import sys
import math
import argparse
from itertools import product

import numpy as np

from surrogate import (Config, train_one, write_results, print_best,
                       load_and_prepare, DATA_PATH, RESULTS_DIR)

# 结果统一写到 results/ 目录
BASE = RESULTS_DIR
RESULT_KEYS = {"val_rmse_v", "test_rmse_v", "test_mae_v", "test_r2", "val_r2",
               "train_rmse_v", "best_epoch", "duration_s"}


def cfg_signature(cfg: Config):
    """config 的唯一签名, 用于断点续跑去重。"""
    items = sorted((k, v) for k, v in cfg.__dict__.items() if k not in RESULT_KEYS)
    return tuple(items)


def load_done(csv_path):
    if not os.path.exists(csv_path):
        return set()
    import csv as _csv
    done = set()
    with open(csv_path) as f:
        for r in _csv.DictReader(f):
            sig = tuple(sorted((k, r[k]) for k in r if k not in RESULT_KEYS))
            done.add(sig)
    return done


def run_grid(cfg_list, csv_path, verbose_interval=10):
    """遍历 config 列表, 训练并增量写结果, 支持断点续跑。"""
    done = load_done(csv_path)
    n_skip = 0
    for i, cfg in enumerate(cfg_list):
        sig = cfg_signature(cfg)
        if sig in done:
            n_skip += 1
            continue
        print(f"\n[{i+1}/{len(cfg_list)}] {cfg.__dict__}", flush=True)
        res = train_one(cfg)
        write_results(csv_path, cfg, res)
        print(f"  -> val={res['val_rmse_v']:.4f}V test={res['test_rmse_v']:.4f}V "
              f"R2={res['test_r2']:.4f} (ep{res['best_epoch']}, {res['duration_s']}s)", flush=True)
        if (i + 1) % verbose_interval == 0:
            print_best(csv_path)
    if n_skip:
        print(f"  跳过已完成的 {n_skip} 组 (断点续跑)")
    print_best(csv_path)


# ----------------------------------------------------------------------------
# 阶段 A: 架构粗扫
# ----------------------------------------------------------------------------
def stage_a():
    grid = {
        "n_layers": [2, 3, 4, 5, 6],
        "hidden_units": [16, 32, 64, 128, 256, 512],
        "activation": ["relu", "leaky_relu", "gelu", "tanh", "silu"],
        "batch_size": [16, 64, 256, -1],
    }
    cfgs = [Config(n_layers=nl, hidden_units=hu, activation=ac, batch_size=bs)
            for nl, hu, ac, bs in product(*grid.values())]
    print(f"阶段 A: 架构粗扫, 共 {len(cfgs)} 组 (Adam, lr=1e-3)")
    run_grid(cfgs, os.path.join(BASE, "results_a.csv"))


def best_arch():
    """从阶段 A 结果读最优架构。"""
    import csv
    path = os.path.join(BASE, "results_a.csv")
    if not os.path.exists(path):
        return dict(n_layers=3, hidden_units=128, activation="relu", batch_size=64)
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return dict(n_layers=3, hidden_units=128, activation="relu", batch_size=64)
    rows.sort(key=lambda r: float(r["val_rmse_v"]))
    r = rows[0]
    print(f"阶段 A 最优架构: {r['n_layers']}L x {r['hidden_units']} {r['activation']} bs={r['batch_size']} "
          f"(val={float(r['val_rmse_v']):.4f}V)")
    return dict(n_layers=int(r["n_layers"]), hidden_units=int(r["hidden_units"]),
                activation=r["activation"], batch_size=int(r["batch_size"]))


# ----------------------------------------------------------------------------
# 阶段 B: 优化器 / 学习率精扫
# ----------------------------------------------------------------------------
def stage_b():
    arch = best_arch()
    lrs = list(np.logspace(-2, -5, 7))
    grid = {
        "optimizer": ["adam", "adamw", "sgd", "rmsprop", "nadam"],
        "lr": lrs,
        "scheduler": ["none", "cosine", "plateau"],
        "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
        "dropout": [0.0, 0.1, 0.3],
    }
    cfgs = [Config(**arch, optimizer=op, lr=lr, scheduler=sc, weight_decay=wd, dropout=do)
            for op, lr, sc, wd, do in product(*grid.values())]
    print(f"阶段 B: 优化器/学习率精扫, 共 {len(cfgs)} 组")
    run_grid(cfgs, os.path.join(BASE, "results_b.csv"))


# ----------------------------------------------------------------------------
# 阶段 C: 精调 + 稳定性验证
# ----------------------------------------------------------------------------
def top_configs(n=10):
    import csv
    rows = []
    for name in ("results_a.csv", "results_b.csv"):
        path = os.path.join(BASE, name)
        if os.path.exists(path):
            rows += list(csv.DictReader(open(path)))
    rows.sort(key=lambda r: float(r["val_rmse_v"]))
    # 去重(按架构+超参), 取前 n
    seen, out = set(), []
    for r in rows:
        sig = tuple(sorted((k, r[k]) for k in r if k not in RESULT_KEYS))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(r)
        if len(out) >= n:
            break
    return out


def stage_c():
    seeds = [42, 1, 7, 123, 2024]
    top = top_configs(10)
    print(f"阶段 C: 对 Top-{len(top)} 组合各跑 {len(seeds)} 个种子")

    cfgs = []
    for r in top:
        base = {k: (type(Config()).__dict__[k])(r[k]) for k in r if k not in RESULT_KEYS}
        for s in seeds:
            cfgs.append(Config(**base, seed=s))

    # ablation: 最优组合的 log_n / input_norm 消融
    best = top[0]
    base = {k: (type(Config()).__dict__[k])(r[k]) for k in best if k not in RESULT_KEYS}
    base = {k: v for k, v in base.items() if k != "seed"}
    for ln in (True, False):
        for nm in ("std", "minmax"):
            cfgs.append(Config(**base, seed=42, log_n=ln, input_norm=nm))

    run_grid(cfgs, os.path.join(BASE, "results_c.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["A", "B", "C"])
    args = ap.parse_args()
    print(f"device 使用中...")
    import torch
    from surrogate import DEVICE
    print(f"  torch {torch.__version__}, device = {DEVICE}")
    {"A": stage_a, "B": stage_b, "C": stage_c}[args.stage]()
