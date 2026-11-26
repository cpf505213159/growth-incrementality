"""图表输出：统一字体、配色与落盘路径。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

INK = "#1f2933"
MUTED = "#8a94a6"
BLUE = "#2f6feb"
ORANGE = "#e8833a"
RED = "#d64545"
TEAL = "#2f9e8f"


def _save(fig, path: Path) -> None:
    """同时落 PNG 与 SVG。

    PNG 给本地预览用；SVG 是矢量、体积小、在 GitHub 上放大不糊，
    所以仓库里提交的是 SVG，PNG 走 .gitignore。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def did_event_study(weekly: pd.DataFrame, holdout: dict, path: Path) -> None:
    """处理组与对照组的订单走势，停投窗口用阴影标出。"""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    base = weekly.iloc[:4]
    t = weekly["treated_mean"] / base["treated_mean"].mean()
    c = weekly["control_mean"] / base["control_mean"].mean()

    ax.plot(weekly["week_idx"], t, color=BLUE, lw=2, label="处理组（西安 / 郑州）")
    ax.plot(weekly["week_idx"], c, color=MUTED, lw=2, ls="--", label="对照组（其余 6 城）")
    ax.axvspan(holdout["start_day"] / 7, holdout["end_day"] / 7, color=ORANGE, alpha=0.12)
    ax.annotate(
        "停投信息流 6 周",
        xy=(holdout["start_day"] / 7 + 0.4, ax.get_ylim()[1] * 0.97),
        fontsize=9,
        color=ORANGE,
        va="top",
    )
    ax.axhline(1.0, color=MUTED, lw=0.8, alpha=0.6)
    ax.set_xlabel("周序")
    ax.set_ylabel("订单指数（前 4 周 = 1）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _save(fig, path)


def reported_vs_true(scorecard: pd.DataFrame, path: Path) -> None:
    """报表 ROI 与增量 ROI 的对比：每 1 元投放换回多少 GMV。"""
    df = scorecard.sort_values("reported_roi", ascending=True)
    y = np.arange(len(df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.barh(y + h / 2, df["reported_roi"], height=h, color=ORANGE, label="末次点击报表 ROI")
    ax.barh(y - h / 2, df["true_roi"], height=h, color=BLUE, label="地理实验校准的增量 ROI")
    ax.set_yticks(y, df["channel"])
    ax.set_xlabel("GMV / 花费（倍）")
    for i, (r, t) in enumerate(zip(df["reported_roi"], df["true_roi"])):
        ax.text(r + 0.15, i + h / 2, f"{r:.1f}×", va="center", fontsize=8, color=ORANGE)
        ax.text(t + 0.15, i - h / 2, f"{t:.1f}×", va="center", fontsize=8, color=BLUE)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _save(fig, path)


def marginal_curve(marginal: pd.DataFrame, path: Path) -> None:
    """当前投放水平下的边际回报，从高到低。"""
    df = marginal.sort_values("marginal_gmv_roi")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    colors = [TEAL if v >= df["marginal_gmv_roi"].median() else MUTED for v in df["marginal_gmv_roi"]]
    ax.barh(df["channel"], df["marginal_gmv_roi"], color=colors, height=0.55)
    for i, v in enumerate(df["marginal_gmv_roi"]):
        ax.text(v + 0.01, i, f"{v:.2f}×", va="center", fontsize=9, color=INK)
    ax.set_xlabel("再投 1 元的边际 GMV 回报（倍）")
    _save(fig, path)


def allocation_shift(alloc: dict, channels: list[str], path: Path) -> None:
    """历史分配与等边际最优分配的渠道占比对比。"""
    hist = alloc["scenarios"]["历史分配"]["spend"]
    opt = alloc["scenarios"]["等边际再分配"]["spend"]
    hist_pct = hist / hist.sum() * 100
    opt_pct = opt / opt.sum() * 100
    y = np.arange(len(channels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.barh(y + h / 2, hist_pct, height=h, color=MUTED, label="历史分配")
    ax.barh(y - h / 2, opt_pct, height=h, color=BLUE, label="等边际最优")
    ax.set_yticks(y, channels)
    ax.set_xlabel("预算占比（%）")
    for i in range(len(channels)):
        ax.text(hist_pct[i] + 0.4, i + h / 2, f"{hist_pct[i]:.0f}%", va="center", fontsize=8, color=MUTED)
        ax.text(opt_pct[i] + 0.4, i - h / 2, f"{opt_pct[i]:.0f}%", va="center", fontsize=8, color=BLUE)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _save(fig, path)


def decay_grid(grid: pd.DataFrame, best: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(grid["decay"], grid["sse"], color=BLUE, marker="o", ms=3, lw=1.6)
    ax.axvline(best, color=ORANGE, ls="--", lw=1.2)
    ax.set_xlabel("adstock 衰减系数 δ")
    ax.set_ylabel("残差平方和")
    ax.annotate(f"选中 δ = {best:.2f}", xy=(best, grid["sse"].max()), xytext=(6, -6),
                textcoords="offset points", fontsize=9, color=ORANGE)
    _save(fig, path)
