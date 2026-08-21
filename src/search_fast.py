"""
聚焦快速搜索: 放弃全网格, 只在有希望的区间里快速精扫。
Phase1: 架构 (固定 Adam) -> Phase2: 优化器/学习率 (固定最优架构)
产出: results_fast1.csv, results_fast2.csv
"""

import os
import csv
from itertools import product

import numpy as np

from surrogate import Config, write_results, RESULTS_DIR
from run_search import run_grid, cfg_signature, load_done, print_best

# 结果统一写到 results/ 目录
BASE = RESULTS_DIR


def best_row(path):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None
    rows.sort(key=lambda r: float(r["val_rmse_v"]))
    return rows[0]


def phase1():
    grid = dict(
        n_layers=[2, 3, 4, 5],
        hidden_units=[32, 64, 128, 256],
        activation=["relu", "leaky_relu", "gelu"],
        batch_size=[64, 256],
    )
    cfgs = [Config(n_layers=nl, hidden_units=hu, activation=ac, batch_size=bs)
            for nl, hu, ac, bs in product(*grid.values())]
    print(f"Phase1 架构精扫: {len(cfgs)} 组 (Adam, lr=1e-3)")
    run_grid(cfgs, os.path.join(BASE, "results_fast1.csv"), verbose_interval=20)


def phase2():
    best = best_row(os.path.join(BASE, "results_fast1.csv"))
    arch = dict(n_layers=int(best["n_layers"]), hidden_units=int(best["hidden_units"]),
                activation=best["activation"], batch_size=int(best["batch_size"]))
    print(f"Phase1 最优架构: {arch} (val={float(best['val_rmse_v']):.3f}V)")
    grid = dict(
        optimizer=["adam", "adamw", "rmsprop", "nadam", "sgd"],
        lr=[1e-3, 3e-4, 1e-4],
        weight_decay=[0.0, 1e-4],
        scheduler=["none", "cosine"],
    )
    cfgs = [Config(**arch, optimizer=op, lr=lr, weight_decay=wd, scheduler=sc)
            for op, lr, wd, sc in product(*grid.values())]
    print(f"Phase2 优化器/学习率精扫: {len(cfgs)} 组")
    run_grid(cfgs, os.path.join(BASE, "results_fast2.csv"), verbose_interval=20)


if __name__ == "__main__":
    import torch
    from surrogate import DEVICE
    print(f"torch {torch.__version__}, device = {DEVICE}")
    phase1()
    phase2()
