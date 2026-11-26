"""投放面板模拟器：生成「城市 × 渠道 × 日」的投放与订单面板，并保留真值。

为什么需要模拟器
----------------
真实投放日志属于公司内部数据，无法公开。但增量评估方法本身可以被验证：
只要我们知道数据生成过程（DGP）里的真实响应函数，就能检查 DID 与 MMM
能否把真值估回来。本模块就是那个 DGP。

DGP 的关键设定（都与真实投放业务一致）
------------------------------------
1. 响应函数用指数饱和：inc = K * (1 - exp(-A / s))，A 为 adstock 后的花费。
   越接近 K，边际回报越低——这是「加预算不再有效」的数学表达。
2. 花费存在 adstock 滞后：今天的曝光会在后面几天继续带来转化，衰减系数 0.35。
3. 自然订单（organic）与投放无关，但受城市规模、星期、季节与大促影响。
4. 末次点击报表会把一部分自然订单算到渠道头上（leakage）。品牌词与
   联盟导购的泄漏最严重，因为用户本来就会搜品牌词、本来就会走返利站。
   这一项是「报表 ROI 虚高」的唯一来源，也是本项目要拆掉的东西。

运行：python -m src.simulate
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 固定参数

SEED = 20240628
N_DAYS = 728
START = "2024-01-01"
AOV = 180.0  # 客单价（元），用于把订单换算成 GMV

# 城市规模系数：一线 > 新一线 > 二线
CITIES: dict[str, float] = {
    "北京": 1.35,
    "上海": 1.30,
    "杭州": 1.05,
    "成都": 0.95,
    "武汉": 0.86,
    "西安": 0.74,
    "长沙": 0.68,
    "郑州": 0.66,
}

# 渠道真实响应参数：K = 饱和订单量（该城市基准规模下），s = 半饱和花费尺度
CHANNELS: dict[str, dict[str, float]] = {
    "品牌词SEM": {"base_spend": 4500, "K": 176.0, "s": 9000.0, "leak": 0.14},
    "通用词SEM": {"base_spend": 3500, "K": 116.0, "s": 5200.0, "leak": 0.07},
    "信息流": {"base_spend": 5500, "K": 180.0, "s": 7000.0, "leak": 0.05},
    "联盟导购": {"base_spend": 2000, "K": 60.0, "s": 3000.0, "leak": 0.12},
    "短视频": {"base_spend": 1200, "K": 60.0, "s": 1500.0, "leak": 0.01},
}

DECAY = 0.35  # adstock 衰减系数（真值）
ORGANIC_BASE = 1200.0  # 单城市单日自然订单基准
WEEKLY_ORGANIC = np.array([0.92, 0.95, 0.98, 1.00, 1.06, 1.12, 1.05])  # 周一..周日

# 各渠道的排期节奏（flighting）。真实投放里每个渠道的预算曲线都不一样：
# 品牌词平稳、信息流按双周节奏冲量、联盟年中加码、短视频是后起的新渠道。
# 如果所有渠道同涨同跌，时间固定效应一吸收，MMM 就分不清谁贡献了什么——
# 这也是实践中「渠道预算必须错峰」的原因之一。
# 注意节奏必须是「周级」的：日级脉冲（比如每三天冲一次）在按周聚合后，
# 非线性响应会产生 Jensen 偏差，周度模型再准也对不上。
CHANNEL_TIMING = {
    "品牌词SEM": lambda d: 1.0 + 0.05 * np.sin(2 * np.pi * d / 45.0),
    "通用词SEM": lambda d: 1.0 + 0.08 * np.sin(2 * np.pi * d / 30.0 + 1.0),
    "信息流": lambda d: 1.0 + 0.32 * np.sin(2 * np.pi * d / 56.0) - 0.22 * np.clip((d - 120) / 60.0, 0, 1),
    "联盟导购": lambda d: 1.0 + 0.30 * np.clip((d - 60) / 30.0, 0, 1),
    "短视频": lambda d: 0.55 + 0.90 * np.clip((d - 30) / 90.0, 0, 1),
}

# 渠道各自的星期效应：短视频周末更集中，品牌词工作日更稳
WEEKLY_CHANNEL = {
    "品牌词SEM": np.array([1.05, 1.04, 1.02, 1.00, 0.98, 0.94, 0.97]),
    "通用词SEM": np.array([1.02, 1.02, 1.00, 1.00, 0.99, 0.98, 0.99]),
    "信息流": np.array([0.96, 0.97, 0.99, 1.00, 1.03, 1.06, 1.04]),
    "联盟导购": np.array([0.98, 0.99, 1.00, 1.00, 1.01, 1.03, 1.02]),
    "短视频": np.array([0.90, 0.92, 0.96, 1.00, 1.08, 1.16, 1.10]),
}

# 地理 holdout：两个城市在第 91~132 天停投信息流
HOLDOUT_CITIES = ("西安", "郑州")
HOLDOUT_CHANNEL = "信息流"
HOLDOUT_START_DAY = 90
HOLDOUT_END_DAY = 132


def _ramp(dates: pd.DatetimeIndex) -> np.ndarray:
    """618 大促爬坡：每年 6 月 1 日起 25 天从 1.0 线性升到 1.45。

    两年样本里这个爬坡会出现两次，正好检验模型会不会把季节性误当投放效果。
    """
    doy = dates.day_of_year.to_numpy()
    ramp = np.ones(len(dates), dtype=float)
    mask = (doy >= 152) & (doy <= 176)
    ramp[mask] = 1.0 + 0.45 * (doy[mask] - 152) / 24.0
    return ramp


def build_panel(seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=N_DAYS, freq="D")
    iso = dates.isocalendar()
    week_key = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    day_index = np.arange(N_DAYS)
    ramp = _ramp(dates)
    dow = dates.day_of_week.to_numpy()

    rows: list[pd.DataFrame] = []

    for city, cf in CITIES.items():
        organic = (
            ORGANIC_BASE
            * cf
            * WEEKLY_ORGANIC[dow]
            * (1.0 + 0.0008 * day_index)
            * ramp
            * rng.lognormal(mean=0.0, sigma=0.03, size=N_DAYS)
        )
        for channel, p in CHANNELS.items():
            # 周度预算决策冲击：真实投放里预算每周被重新分配，
            # 各渠道的周度波动并不完全同步，这部分独立变动是识别渠道效应的关键。
            week_shock = rng.lognormal(mean=0.0, sigma=0.30, size=(N_DAYS // 7) + 2)
            spend = (
                p["base_spend"]
                * cf
                * WEEKLY_CHANNEL[channel][dow]
                * CHANNEL_TIMING[channel](day_index)
                * week_shock[day_index // 7]
                * rng.lognormal(mean=0.0, sigma=0.15, size=N_DAYS)
            )
            # 停投窗口：花费记为 0，orders 只保留自然部分
            halt = np.zeros(N_DAYS, dtype=bool)
            if city in HOLDOUT_CITIES and channel == HOLDOUT_CHANNEL:
                halt[HOLDOUT_START_DAY:HOLDOUT_END_DAY] = True
            spend_cf = spend.copy()
            spend = np.where(halt, 0.0, spend)

            # 两条 adstock：实际投放（停投期花费为 0）与「没停投」的反事实
            adstock = np.zeros(N_DAYS)
            adstock_cf = np.zeros(N_DAYS)
            for t in range(N_DAYS):
                prev = adstock[t - 1] if t > 0 else 0.0
                adstock[t] = spend[t] + DECAY * prev
                prev_cf = adstock_cf[t - 1] if t > 0 else 0.0
                adstock_cf[t] = spend_cf[t] + DECAY * prev_cf

            inc = p["K"] * cf * (1.0 - np.exp(-adstock / (p["s"] * cf))) * ramp ** 0.5
            inc_cf = p["K"] * cf * (1.0 - np.exp(-adstock_cf / (p["s"] * cf))) * ramp ** 0.5
            observed_noise = rng.lognormal(mean=0.0, sigma=0.015, size=N_DAYS)

            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "city": city,
                        "channel": channel,
                        "week": week_key.to_numpy(),
                        "dow": dow,
                        "spend": np.round(spend, 2),
                        "adstock_spend": np.round(adstock, 2),
                        "true_inc_orders": inc * observed_noise,
                        "true_inc_cf": inc_cf * observed_noise,
                        "organic_orders": organic,
                        "reported_orders": np.round(
                            inc * observed_noise + p["leak"] * organic, 2
                        ),
                        "halted": halt.astype(int),
                    }
                )
            )

    panel = pd.concat(rows, ignore_index=True)

    # 城市日总量：观测订单 = 自然订单 + 各渠道真实增量
    inc_by_city_day = (
        panel.groupby(["city", "date"], as_index=False)["true_inc_orders"].sum()
    )
    organic_by_city_day = (
        panel.groupby(["city", "date"], as_index=False)["organic_orders"].first()
    )
    city_day = inc_by_city_day.merge(organic_by_city_day, on=["city", "date"])
    city_day["orders"] = city_day["organic_orders"] + city_day["true_inc_orders"]
    city_day["orders"] = (
        city_day["orders"]
        * rng.lognormal(mean=0.0, sigma=0.01, size=len(city_day))
    ).round(2)

    panel = panel.merge(
        city_day[["city", "date", "orders"]], on=["city", "date"], how="left"
    )

    truth = {
        "seed": SEED,
        "aov": AOV,
        "decay": DECAY,
        "n_days": N_DAYS,
        "channels": CHANNELS,
        "cities": CITIES,
        "holdout": {
            "cities": list(HOLDOUT_CITIES),
            "channel": HOLDOUT_CHANNEL,
            "start_day": HOLDOUT_START_DAY,
            "end_day": HOLDOUT_END_DAY,
        },
    }
    return panel, truth


def save(panel: pd.DataFrame, truth: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_dir / "panel.csv", index=False, encoding="utf-8")
    # 真实响应函数只用于「评估方法是否估得回来」，不参与建模
    (out_dir / "ground_truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    panel, truth = build_panel()
    save(panel, truth, root / "outputs")
    per_city_day = panel.drop_duplicates(["city", "date"])
    daily = per_city_day.groupby("date")["orders"].sum() / panel["city"].nunique()
    print(f"面板行数 {len(panel):,}｜日期 {panel['date'].min().date()} ~ {panel['date'].max().date()}")
    print(f"单城市日均订单 {daily.mean():,.0f}｜日均总花费 {panel.groupby('date')['spend'].sum().mean():,.0f} 元")
