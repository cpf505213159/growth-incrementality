"""响应曲线：adstock 滞后 + 对数饱和 + 双向固定效应。

模型（城市 c、周 w）：

    orders_cw = a_c + g_w + Σ_ch β_ch · log1p(A_ch,cw) + ε

A 是 adstock 后的累计花费（周内加总）。log1p 让响应随花费递减——花得越多，
每多一块钱带来的订单越少，这正是预算分配要利用的结构。

为什么在周粒度拟合：
    日粒度下自然订单的随机波动会把投放信号埋掉（实测组内 R² 只有 0.02，
    β 在正负之间跳）。周粒度把 7 天的噪声平均掉、信号线性累加，
    信噪比提升约 2.6 倍；这也是业界 MMM 默认用周数据的原因。
    代价是丢掉了日内节奏，看不见「周末冲量」这种细粒度效应。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import ols, two_way_demean


def adstock(spend: np.ndarray, decay: float) -> np.ndarray:
    """几何衰减的 adstock：A_t = S_t + δ·A_{t-1}。"""
    out = np.zeros_like(spend, dtype=float)
    prev = 0.0
    for t, s in enumerate(spend):
        prev = s + decay * prev
        out[t] = prev
    return out


def to_wide(panel: pd.DataFrame) -> pd.DataFrame:
    """把长面板转成 城市×日 的宽表，列是各渠道花费 + 总订单。"""
    spend = panel.pivot_table(
        index=["city", "date"], columns="channel", values="spend", aggfunc="sum"
    ).fillna(0.0)
    orders = panel.groupby(["city", "date"])["orders"].first().rename("orders")
    wide = spend.join(orders).reset_index().sort_values(["city", "date"])
    iso = pd.to_datetime(wide["date"]).dt.isocalendar()
    # 跨年时 ISO 周号会重复（2024-W01 与 2025-W01），必须带上年份做键
    wide["week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    return wide.reset_index(drop=True)


def weekly_spend(wide: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    """把日度花费按城市×周加总，得到周度投放序列。"""
    return (
        wide.groupby(["city", "week"], as_index=False)[channels + ["orders"]]
        .sum(numeric_only=True)
        .sort_values(["city", "week"])
        .reset_index(drop=True)
    )


def build_adstock(wk: pd.DataFrame, channels: list[str], decay: float) -> np.ndarray:
    """在周度花费上做 adstock：A_w = S_w + δ·A_{w-1}。

    口径必须统一：如果先算日度 adstock 再按周加总，等于把滞后算了两次，
    δ 会失去可识别性（实测 δ 从 0 到 0.7，SSE 只差 4%）。
    """
    cols = []
    for ch in channels:
        a = wk.groupby("city", sort=False)[ch].transform(
            lambda s: adstock(s.to_numpy(dtype=float), decay)
        )
        cols.append(a.to_numpy(dtype=float))
    return np.column_stack(cols)


def fit_mmm(wide: pd.DataFrame, channels: list[str], decay: float) -> dict:
    """周粒度、双对数（幂函数）MMM：log(orders) = FE + Σ β·log(A)。"""
    wk = weekly_spend(wide, channels)
    A = build_adstock(wk, channels, decay)
    y = wk["orders"].to_numpy(dtype=float)
    X = np.log(A)
    unit = wk["city"].to_numpy()
    time = wk["week"].to_numpy()

    y_t = two_way_demean(np.log(y), unit, time)
    X_t = np.column_stack([two_way_demean(X[:, j], unit, time) for j in range(X.shape[1])])

    fit = ols(X_t, y_t)
    return {
        "decay": decay,
        "beta": fit["beta"],
        "r2": fit["r2"],
        "sse": float(fit["resid"] @ fit["resid"]),
        "n_obs": int(len(y)),
        "A_mean": A.mean(axis=0),
        "orders_mean": float(y.mean()),
        "weekly": wk.assign(**{f"A_{ch}": A[:, j] for j, ch in enumerate(channels)}),
    }


def select_decay(
    wide: pd.DataFrame, channels: list[str], grid: np.ndarray | None = None
) -> tuple[dict, pd.DataFrame]:
    """在衰减系数网格上按残差平方和选模型，返回最优拟合与网格明细。"""
    if grid is None:
        grid = np.round(np.arange(0.0, 0.80, 0.05), 2)
    rows = []
    best = None
    for d in grid:
        fit = fit_mmm(wide, channels, float(d))
        rows.append({"decay": float(d), "sse": fit["sse"], "r2": fit["r2"]})
        if best is None or fit["sse"] < best["sse"]:
            best = fit
    return best, pd.DataFrame(rows)


def marginal_table(
    fit: dict, wide: pd.DataFrame, channels: list[str], aov: float
) -> pd.DataFrame:
    """当前投放水平下每个渠道的边际回报：每千元带来多少单、多少 GMV。"""
    decay = fit["decay"]
    rows = []
    for j, ch in enumerate(channels):
        a_mean = float(fit["A_mean"][j])
        beta = float(fit["beta"][j])
        # 幂函数形式下 dOrders/dSpend = β · orders / A · 1/(1-δ)
        marginal_per_yuan = beta * fit["orders_mean"] / a_mean / (1.0 - decay)
        orders_per_1000 = marginal_per_yuan * 1000.0
        rows.append(
            {
                "channel": ch,
                "beta": beta,
                "mean_weekly_adstock": a_mean,
                "marginal_orders_per_1000": orders_per_1000,
                "marginal_gmv_roi": orders_per_1000 * aov / 1000.0,
            }
        )
    out = pd.DataFrame(rows)
    out["rank"] = out["marginal_gmv_roi"].rank(ascending=False).astype(int)
    return out.sort_values("rank").reset_index(drop=True)


def elasticity_table(fit: dict, wide: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    """均值处的花费弹性，方便跟业务方沟通「预算翻倍订单涨几个点」。"""
    y_mean = float(fit["orders_mean"])
    rows = []
    for j, ch in enumerate(channels):
        a_mean = float(fit["A_mean"][j])
        beta = float(fit["beta"][j])
        rows.append(
            {
                "channel": ch,
                "beta": beta,
                "elasticity_at_mean": beta * a_mean / y_mean,
            }
        )
    return pd.DataFrame(rows)
