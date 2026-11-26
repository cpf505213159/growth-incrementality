"""一条命令跑完 P1：模拟 → 地理实验 DID → 响应曲线 MMM → 预算分配 → 图表与指标。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import plots  # noqa: E402
from src.allocate import evaluate_scenarios  # noqa: E402
from src.did import (  # noqa: E402
    did_by_week,
    estimate_naive,
    estimate_twfe,
    parallel_trend_check,
    prepare_city_day,
)
from src.response import (  # noqa: E402
    elasticity_table,
    marginal_table,
    select_decay,
    to_wide,
    weekly_spend,
)
from src.simulate import AOV, CHANNELS, build_panel, save  # noqa: E402


def channel_scorecard(panel: pd.DataFrame) -> pd.DataFrame:
    """渠道打分卡：报表 ROI、真实增量 ROI、虚高倍数。

    真实增量 ROI 只有在我们掌握 DGP 时才拿得到，现实中它由地理实验校准，
    这里把它当作评估模型是否靠谱的标尺。
    """
    g = (
        panel.groupby("channel")
        .agg(spend=("spend", "sum"), true_inc=("true_inc_orders", "sum"),
             reported=("reported_orders", "sum"))
        .reset_index()
    )
    g["reported_roi"] = g["reported"] * AOV / g["spend"]
    g["true_roi"] = g["true_inc"] * AOV / g["spend"]
    g["inflation"] = g["reported_roi"] / g["true_roi"]
    g["cac_reported"] = g["spend"] / g["reported"]
    g["cac_true"] = g["spend"] / g["true_inc"]
    return g.sort_values("true_roi", ascending=False).reset_index(drop=True)


def main() -> None:
    out = ROOT / "outputs"
    fig_dir = ROOT / "reports" / "figures"

    panel, truth = build_panel()
    save(panel, truth, out)
    channels = list(CHANNELS.keys())

    # ---------------- 地理 holdout：DID
    city_day = prepare_city_day(panel, truth["holdout"])
    twfe = estimate_twfe(city_day)
    naive = estimate_naive(city_day)
    trend = parallel_trend_check(city_day, truth["holdout"]["start_day"])

    h = truth["holdout"]
    date_index = city_day["date"].sort_values().unique()
    mask = (
        panel["channel"].eq(h["channel"])
        & panel["city"].isin(h["cities"])
        & panel["date"].between(date_index[h["start_day"]], date_index[h["end_day"] - 1])
    )
    # 真值 = 反事实增量 - 实际增量（停投期广告的 carryover 不会立刻消失）
    truth_att = float(
        panel.loc[mask, "true_inc_cf"].mean() - panel.loc[mask, "true_inc_orders"].mean()
    )

    weekly = did_by_week(city_day)
    weekly.to_csv(out / "did_weekly.csv", index=False, encoding="utf-8")

    # ---------------- 响应曲线：训练集剔除停投周
    wide = to_wide(panel)
    halt_weeks = panel[panel["halted"] == 1].groupby(["city", "week"]).size().rename("halt_days")
    wide_clean = (
        wide.merge(halt_weeks.reset_index(), on=["city", "week"], how="left")
        .fillna({"halt_days": 0})
        .query("halt_days == 0")
        .drop(columns=["halt_days"])
        .reset_index(drop=True)
    )
    fit, grid = select_decay(wide_clean, channels)
    marg = marginal_table(fit, wide_clean, channels, AOV)
    elast = elasticity_table(fit, wide_clean, channels)

    # ---------------- 预算分配
    wk = weekly_spend(wide_clean, channels)
    historical = np.array([wk[ch].mean() for ch in channels])
    score = channel_scorecard(panel)
    reported = np.array([score.set_index("channel").loc[ch, "reported_roi"] for ch in channels])
    alloc = evaluate_scenarios(historical, fit["beta"], reported, channels, truth)

    # ---------------- 落盘
    score.merge(marg[["channel", "marginal_gmv_roi"]], on="channel").to_csv(
        out / "channel_scorecard.csv", index=False, encoding="utf-8"
    )
    marg.to_csv(out / "marginal_roi.csv", index=False, encoding="utf-8")
    elast.to_csv(out / "elasticity.csv", index=False, encoding="utf-8")
    grid.to_csv(out / "decay_grid.csv", index=False, encoding="utf-8")

    rows = []
    for name, s in alloc["scenarios"].items():
        row = {"scenario": name, "spend_total": float(s["spend"].sum()),
               "true_inc_orders": s["true_inc_orders"], "lift": s.get("lift", 0.0)}
        for ch, v in zip(channels, s["spend"]):
            row[f"spend_{ch}"] = float(v)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "allocation.csv", index=False, encoding="utf-8")

    plots.did_event_study(weekly, h, fig_dir / "did_event_study.png")
    plots.reported_vs_true(score, fig_dir / "reported_vs_true_roi.png")
    plots.marginal_curve(marg, fig_dir / "marginal_roi.png")
    plots.allocation_shift(alloc, channels, fig_dir / "allocation_shift.png")
    plots.decay_grid(grid, fit["decay"], fig_dir / "decay_grid.png")

    metrics = {
        "data": {
            "rows": int(len(panel)),
            "cities": int(panel["city"].nunique()),
            "channels": int(panel["channel"].nunique()),
            "days": int(panel["date"].nunique()),
            "weeks": int(panel["week"].nunique()),
            "total_spend": float(panel["spend"].sum()),
            "aov": AOV,
            "inc_share": float(
                panel["true_inc_orders"].sum()
                / (panel["true_inc_orders"].sum()
                   + panel.drop_duplicates(["city", "date"])["organic_orders"].sum())
            ),
        },
        "did": {
            "att_log_points": twfe["coef"], "se": twfe["se"], "p": twfe["p"],
            "att_pct": twfe["att_pct"],
            "att_orders": twfe["att_orders"],
            "ci_orders": twfe["ci_orders"],
            "truth_orders": truth_att,
            "recovery": twfe["att_orders"] / truth_att,
            "naive_level_diff": naive["naive_diff"],
            "naive_pct_drop": naive["naive_diff"] / naive["treated_pre"],
            "pre_trend_p": trend["p"],
            "pre_trend_pct_per_day": trend["rel_slope_pct_per_day"],
        },
        "mmm": {"decay": fit["decay"], "r2": fit["r2"], "n_obs": fit["n_obs"],
                "n_train_weeks": int(fit["weekly"].shape[0])},
        "allocation": {
            "budget_daily_platform": alloc["budget_daily_platform"],
            "history_inc": alloc["scenarios"]["历史分配"]["true_inc_orders"],
            **{k: {"inc": v["true_inc_orders"], "lift": v.get("lift", 0.0)}
               for k, v in alloc["scenarios"].items()},
        },
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 66)
    print("地理实验 DID：停投信息流 6 周对日均订单的影响")
    print(f"  对数 DID = {twfe['coef']:+.3f}（≈{twfe['att_pct']:+.1%}，p={twfe['p']:.1e}）")
    print(f"  换算订单 = {twfe['att_orders']:+.1f} 单/日"
          f"（95% CI {twfe['ci_orders'][0]:+.1f} ~ {twfe['ci_orders'][1]:+.1f}）")
    print(f"  真值     = {-truth_att:+.1f} 单/日 → 回收率 {twfe['att_orders'] / truth_att:.0%}")
    print(f"  朴素前后差 = {naive['naive_diff']:+.1f} 单/日（把季节性也算成投放效果）")
    print(f"  预处理期趋势 p = {trend['p']:.3f}")
    print("-" * 66)
    print(f"MMM：δ={fit['decay']:.2f}，R²={fit['r2']:.3f}，训练样本 {fit['n_obs']} 个城市周")
    print(score[["channel", "reported_roi", "true_roi", "inflation"]].round(2).to_string(index=False))
    print("-" * 66)
    print(f"预算：全平台日均 {alloc['budget_daily_platform']:,.0f} 元")
    for name in ["历史分配", "等边际再分配", "跟随报表 ROI", "砍短视频转投联盟", "平均分配"]:
        s = alloc["scenarios"][name]
        print(f"  {name:<12} 真增量 {s['true_inc_orders']:,.0f} 单/日（{s.get('lift', 0):+.1%}）")
    print("=" * 66)


if __name__ == "__main__":
    main()
