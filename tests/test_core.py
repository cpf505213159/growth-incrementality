"""核心逻辑的单元测试。

重点测三件容易写错、写错了又不容易发现的事：
1. adstock 的递推
2. 双向去均值是否真的消除了单位与时间效应（这里踩过坑：多加了一次总均值）
3. DID 能不能把已知的效应估回来

运行：python -m pytest tests -q   或   python tests/test_core.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocate import allocate_by_beta  # noqa: E402
from src.response import adstock  # noqa: E402
from src.stats import two_way_demean  # noqa: E402


def test_adstock_recursive() -> None:
    spend = np.array([100.0, 0.0, 0.0, 50.0])
    out = adstock(spend, 0.5)
    expected = np.array([100.0, 50.0, 25.0, 62.5])
    assert np.allclose(out, expected), out


def test_two_way_demean_removes_effects() -> None:
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(6), 10)
    time = np.tile(np.arange(10), 6)
    values = rng.normal(size=60) + unit * 3.0 + time * 2.0

    out = two_way_demean(values, unit, time)
    assert abs(np.mean([out[unit == u].mean() for u in np.unique(unit)])) < 1e-8
    assert abs(np.mean([out[time == t].mean() for t in np.unique(time)])) < 1e-8
    # 去均值不改变总均值
    assert abs(out.mean() - 0.0) < 1e-8


def test_did_recovers_known_effect() -> None:
    """造一个效应已知的面板：处理组在 t>=5 掉了 20%，其余都是共同趋势。"""
    rng = np.random.default_rng(7)
    n_unit, n_time = 10, 20
    rows = []
    for u in range(n_unit):
        for t in range(n_time):
            base = 100 + u * 5 + t * 2
            treated = 1 if u < 3 else 0
            post = 1 if t >= 10 else 0
            y = base * (0.8 if treated and post else 1.0) * rng.lognormal(0, 0.02)
            rows.append({"city": u, "date": t, "orders": y, "D": treated * post,
                         "treated_city": treated, "post": post})
    df = pd.DataFrame(rows)

    from src.did import estimate_twfe

    res = estimate_twfe(df)
    # 真实效应是 -20%（对数尺度约 -0.223），允许 ±3 个标准误
    assert abs(res["coef"] + 0.223) < max(3 * res["se"], 0.03), res


def test_allocation_uses_full_budget() -> None:
    beta = np.array([0.04, 0.03, 0.05, 0.02, 0.02])
    out = allocate_by_beta(beta, budget=1_000_000)
    assert abs(out.sum() - 1_000_000) < 1e-6
    assert np.all(out > 0)
    # 弹性越大分到越多
    assert out[2] > out[0] > out[1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"✓ {name}")
