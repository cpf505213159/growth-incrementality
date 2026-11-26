"""统一的数据装载入口，给 Notebook 与脚本共用。

Notebook 里最怕的就是「每个格子各读一遍 CSV」，
读法不一致会导致同一份数据在不同章节里口径不同。这里收口成一个函数。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .simulate import build_panel, save


def load_panel(root: Path | str, rebuild: bool = False) -> tuple[pd.DataFrame, dict]:
    """读取面板与真值；不存在（或强制重建）时调用模拟器生成。

    返回 (panel, truth)。truth 只在评估环节使用，不参与建模。
    """
    root = Path(root)
    out = root / "outputs"
    panel_path = out / "panel.csv"
    truth_path = out / "ground_truth.json"

    if rebuild or not panel_path.exists() or not truth_path.exists():
        panel, truth = build_panel()
        save(panel, truth, out)
        return panel, truth

    panel = pd.read_csv(panel_path, parse_dates=["date"])
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    return panel, truth


def channel_order() -> list[str]:
    """固定的渠道展示顺序，避免每张图排序不同导致读者来回对照。"""
    from .simulate import CHANNELS

    return list(CHANNELS.keys())
