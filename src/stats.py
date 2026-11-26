"""最小统计内核：双向固定效应 OLS + 聚类稳健标准误。

刻意不依赖 statsmodels / scipy：
本项目要交付「clone 下来就能跑」的仓库，依赖越少越好；
而且双向固定效应的实现只有二十行，自己能讲清楚比调包更有价值。

约定：所有函数只吃 numpy 数组，输入输出都不带 pandas 索引。
"""

from __future__ import annotations

import math

import numpy as np


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """标准正态分位数，用 Acklam 有理逼近（绝对误差 < 1e-9）。"""
    if not 0.0 < p < 1.0:
        raise ValueError("p 必须在 (0,1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def two_way_demean(values: np.ndarray, unit: np.ndarray, time: np.ndarray) -> np.ndarray:
    """平衡面板的双向去均值：x_it - x̄_i - x̄_t + x̄。

    平衡面板下这一步等价于投影掉单位与时间固定效应的残差，
    比显式构造虚拟变量矩阵省内存，也可直接代入 Frisch-Waugh 定理。

    注意：三项均值必须都从原值算。若写成「先去单位均值、再对结果去时间均值」
    的两步，第二步减掉的是 ȳ_t - ȳ，最终会多加一个 ȳ，整条回归基准就偏了。
    """
    values = np.asarray(values, dtype=float)

    def group_mean(key: np.ndarray) -> np.ndarray:
        uniq, inv = np.unique(key, return_inverse=True)
        sums = np.bincount(inv, weights=values, minlength=len(uniq))
        counts = np.bincount(inv, minlength=len(uniq))
        return (sums / counts)[inv]

    return values - group_mean(unit) - group_mean(time) + values.mean()


def ols(X: np.ndarray, y: np.ndarray) -> dict:
    """最小二乘，返回系数、残差、R²。X 需已包含常数项（若需要）。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"beta": beta, "resid": resid, "r2": r2, "n": len(y)}


def cluster_cov(X: np.ndarray, resid: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """聚类稳健协方差（CR0），带 G/(G-1) 小样本修正。

    聚类数少（本项目 8 个城市）时标准误仍可能偏小，
    报告里必须把这一点写进局限，不能假装置信区间是准的。
    """
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((k, k))
    uniq = np.unique(groups)
    for g in uniq:
        mask = groups == g
        score = X[mask].T @ resid[mask]
        meat += np.outer(score, score)
    g_count = len(uniq)
    adj = g_count / (g_count - 1) * (n - 1) / (n - k)
    return xtx_inv @ meat @ xtx_inv * adj


def wald_summary(beta: float, se: float, df_note: str = "") -> dict:
    """单个系数的检验摘要：t 值、双侧 p、95% 置信区间。"""
    se = float(se)
    if se <= 0 or not np.isfinite(se):
        return {"coef": beta, "se": se, "t": float("nan"), "p": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"), "note": df_note}
    t = beta / se
    p = 2 * (1 - norm_cdf(abs(t)))
    z = norm_ppf(0.975)
    return {"coef": float(beta), "se": se, "t": float(t), "p": float(p),
            "ci_low": float(beta - z * se), "ci_high": float(beta + z * se),
            "note": df_note}
