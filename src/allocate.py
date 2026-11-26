"""预算再分配：等边际回报原则 + 用真值评估。

模型是双对数形式 orders_c = k_c · A_c^β_c，边际为

    dOrders/dS_c = β_c · orders_c / A_c / (1-δ)

令各渠道边际相等（等边际原则），可以解出 A_c ∝ β_c · orders_c。
本项目的困难在于：城市与周固定效应把规模参数 k_c 吸收掉了，
模型只识别得出弹性 β_c，识别不出 orders_c 里各渠道的绝对贡献。
因此这里做一个显式简化——假设各渠道当前贡献份额与弹性同比例，
于是分配规则退化为「按 β_c 比例分配」。这是本方法最主要的局限，
报告与 README 都写明了这一点，评估环节也会用真值把误差量出来。
"""

from __future__ import annotations

import numpy as np


def allocate_by_beta(beta: np.ndarray, budget: float) -> np.ndarray:
    """按弹性比例分配预算（等边际原则在此模型下的解）。"""
    beta = np.asarray(beta, dtype=float)
    if (beta <= 0).any():
        raise ValueError("β 为负的渠道不应参与分配，应直接砍掉")
    return budget * beta / beta.sum()


def true_incremental(spend_pcw: np.ndarray, channels: list[str], truth: dict,
                     n_cities: int) -> float:
    """用真实响应函数评估某方案的全平台日均增量订单。

    spend_pcw 是「单城市×周」花费：先折算单城市日花费，按平均城市规模
    计算响应，再乘城市数。
    """
    cf = float(np.mean(list(truth["cities"].values())))
    decay = float(truth["decay"])
    total = 0.0
    for ch, s in zip(channels, spend_pcw):
        p = truth["channels"][ch]
        daily = s / 7.0
        a = daily / (1.0 - decay) if daily > 0 else 0.0
        total += p["K"] * cf * (1.0 - np.exp(-a / (p["s"] * cf)))
    return float(total * n_cities)


def shift_budget(historical: np.ndarray, channels: list[str], source: str,
                 target: str, ratio: float) -> np.ndarray:
    """模拟一次「拍脑袋」调整：从某渠道砍掉 ratio 比例的预算，转投另一渠道。"""
    out = historical.copy()
    i, j = channels.index(source), channels.index(target)
    moved = out[i] * ratio
    out[i] -= moved
    out[j] += moved
    return out


def evaluate_scenarios(
    historical_pcw: np.ndarray,
    beta: np.ndarray,
    reported_roi: np.ndarray,
    channels: list[str],
    truth: dict,
) -> dict:
    """对照五种方案：历史、等边际再分配、照报表等比、按报表砍短视频、平均分。"""
    budget = float(historical_pcw.sum())
    n_cities = len(truth["cities"])

    mmm = allocate_by_beta(beta, budget)
    naive = budget * reported_roi / reported_roi.sum()
    equal = np.full_like(historical_pcw, budget / len(historical_pcw))
    planned = shift_budget(historical_pcw, channels, "短视频", "联盟导购", 0.40)

    base_inc = true_incremental(historical_pcw, channels, truth, n_cities)
    scenarios = {
        "历史分配": {"spend": historical_pcw, "true_inc_orders": base_inc, "lift": 0.0},
        "等边际再分配": {"spend": mmm, "true_inc_orders": true_incremental(mmm, channels, truth, n_cities)},
        "跟随报表 ROI": {"spend": naive, "true_inc_orders": true_incremental(naive, channels, truth, n_cities)},
        "砍短视频转投联盟": {"spend": planned, "true_inc_orders": true_incremental(planned, channels, truth, n_cities)},
        "平均分配": {"spend": equal, "true_inc_orders": true_incremental(equal, channels, truth, n_cities)},
    }
    for name, s in scenarios.items():
        if name != "历史分配":
            s["lift"] = s["true_inc_orders"] / base_inc - 1.0

    return {
        "budget_pcw": budget,
        "budget_daily_platform": budget / 7.0 * n_cities,
        "scenarios": scenarios,
    }
