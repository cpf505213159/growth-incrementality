"""地理 holdout 的 DID 估计。

场景：运营想砍掉「信息流」，但拿不准它到底带来多少单。于是选两个城市
（西安、郑州）停投 6 周，其余城市照常投放，用它们的走势做反事实。

这里有两个估计量，故意放在一起对比：
1. 朴素 2×2（停投前后比一比）——运营自己在周报里就是这么算的，会把
   季节性、大促爬坡全部算进「投放效果」。
2. 双向固定效应 DID（城市 FE + 日期 FE）——剥掉共同时间冲击与城市基线差异。

真值来自模拟器，只在评估环节使用。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import cluster_cov, ols, two_way_demean, wald_summary


def prepare_city_day(panel: pd.DataFrame, holdout: dict) -> pd.DataFrame:
    """把「城市×渠道×日」面板压成「城市×日」，并标出处理组与停投窗口。"""
    per_city_day = (
        panel.groupby(["city", "date"], as_index=False)
        .agg(orders=("orders", "first"))
        .sort_values(["city", "date"])
        .reset_index(drop=True)
    )
    days = np.sort(panel["date"].unique())
    day_index = {d: i for i, d in enumerate(days)}
    per_city_day["day_index"] = per_city_day["date"].map(day_index)
    per_city_day["treated_city"] = per_city_day["city"].isin(holdout["cities"]).astype(int)
    in_window = per_city_day["day_index"].between(holdout["start_day"], holdout["end_day"] - 1)
    per_city_day["post"] = in_window.astype(int)
    per_city_day["D"] = per_city_day["treated_city"] * per_city_day["post"]
    return per_city_day


def estimate_twfe(df: pd.DataFrame) -> dict:
    """双向固定效应 DID（平衡面板，双向去均值后等价于虚拟变量回归）。

    因变量取对数，不是绝对订单量。原因很实际：订单的季节性是乘性的
    （春节前全平台一起涨 13%），大城市绝对波动天然更大，直接用绝对量
    做 DID 会违反平行趋势，估出来的效应趋近于 0。取对数后比较的是
    「相对变化」，平行趋势才成立；效应再乘基准量换算回订单数。
    """
    y = np.log(df["orders"].to_numpy(dtype=float))
    d = df["D"].to_numpy(dtype=float)
    y_t = two_way_demean(y, df["city"].to_numpy(), df["date"].astype(str).to_numpy())
    d_t = two_way_demean(d, df["city"].to_numpy(), df["date"].astype(str).to_numpy())

    beta = float((d_t @ y_t) / (d_t @ d_t))
    resid = y_t - beta * d_t

    X = d_t.reshape(-1, 1)
    cov = cluster_cov(X, resid, df["city"].to_numpy())
    n_clusters = int(df["city"].nunique())
    summary = wald_summary(beta, float(np.sqrt(cov[0, 0])),
                           f"聚类稳健，{n_clusters} 个城市")

    treated_post = df[(df["treated_city"] == 1) & (df["post"] == 1)]["orders"]
    baseline = float(treated_post.mean())
    summary["baseline_level"] = baseline
    summary["att_pct"] = float(np.expm1(beta))
    summary["att_orders"] = float(np.expm1(beta) * baseline)
    summary["ci_orders"] = [
        float(np.expm1(summary["ci_low"]) * baseline),
        float(np.expm1(summary["ci_high"]) * baseline),
    ]
    summary["n_obs"] = int(len(df))
    return summary


def estimate_naive(df: pd.DataFrame) -> dict:
    """朴素 2×2：把「停投前后差」直接当成效果，不减对照组的变化。"""
    def mean(sub: pd.DataFrame) -> float:
        return float(sub["orders"].mean())

    t_pre = mean(df[(df.treated_city == 1) & (df.post == 0)])
    t_post = mean(df[(df.treated_city == 1) & (df.post == 1)])
    c_pre = mean(df[(df.treated_city == 0) & (df.post == 0)])
    c_post = mean(df[(df.treated_city == 0) & (df.post == 1)])

    return {
        "treated_pre": t_pre,
        "treated_post": t_post,
        "control_pre": c_pre,
        "control_post": c_post,
        "naive_diff": t_post - t_pre,
        "did": (t_post - t_pre) - (c_post - c_pre),
        "baseline_level": t_post,
    }


def parallel_trend_check(df: pd.DataFrame, pre_end: int) -> dict:
    """预处理期平行趋势：用「处理组 × 时间」的交互项看停投前是否已有分化。"""
    pre = df[df["day_index"] < pre_end].copy()
    y = pre["orders"].to_numpy(dtype=float)
    inter = (pre["treated_city"] * pre["day_index"]).to_numpy(dtype=float)
    y_t = two_way_demean(y, pre["city"].to_numpy(), pre["date"].astype(str).to_numpy())
    x_t = two_way_demean(inter, pre["city"].to_numpy(), pre["date"].astype(str).to_numpy())
    fit = ols(x_t.reshape(-1, 1), y_t)
    beta = float(fit["beta"][0])
    cov = cluster_cov(x_t.reshape(-1, 1), fit["resid"], pre["city"].to_numpy())
    s = wald_summary(beta, float(np.sqrt(cov[0, 0])), "预处理期交互项，应为 0")
    s["mean_daily_orders"] = float(pre["orders"].mean())
    s["rel_slope_pct_per_day"] = beta / s["mean_daily_orders"]
    return s


def did_by_week(df: pd.DataFrame) -> pd.DataFrame:
    """事件研究式周度 ATT 近似：处理组/对照组比值相对基期（前 4 周）的变化。"""
    work = df.copy()
    work["week_idx"] = work["day_index"] // 7
    agg = (
        work.groupby(["week_idx", "treated_city"])["orders"]
        .mean()
        .unstack("treated_city")
        .rename(columns={0: "control_mean", 1: "treated_mean"})
        .reset_index()
    )
    agg["ratio"] = agg["treated_mean"] / agg["control_mean"]
    base_ratio = float(agg["ratio"].iloc[:4].mean())
    agg["att_approx"] = (agg["ratio"] / base_ratio - 1.0) * agg["treated_mean"]
    return agg
