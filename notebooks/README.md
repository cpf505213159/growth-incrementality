# Notebook 阅读顺序

四个 Notebook 按"从数据到结论"的顺序排列，每个都能独立运行（共享 `src/` 里的模块，不复制实现）。

| 文件 | 章节 | 回答什么问题 | 关键产出 |
|---|---|---|---|
| `01_data_and_eda.ipynb` | 数据读取 → 字段口径 → 质量检查 → 探索 → 可视化 | 数据长什么样？报表与增量的差距有多大？ | 报表 ROI vs 增量 ROI 对比表；花费与订单走势；渠道花费相关性 |
| `02_geo_experiment_did.ipynb` | 实验设计 → 朴素对比 → DID → 平行趋势 → 真值校验 | 停投信息流一天少多少单？ | -80.8 单/日（回收 88%）；绝对量 DID 的错误演示 |
| `03_response_curve_mmm.ipynb` | 模型形式 → 训练集处理 → δ 选择 → 弹性 → 偏差评估 | 每个渠道的边际回报是多少？ | 边际 ROI 排序；模型与真值的偏差表 |
| `04_budget_allocation.ipynb` | 等边际原则 → 五方案对比 → 真值评估 → 结论与局限 | 钱该怎么挪？挪错的代价是多少？ | 按报表分配 -10.1%；等边际 +0.4% |

## 怎么跑

```bash
pip install -r requirements.txt

# 方式一：Jupyter 交互
jupyter lab            # 打开 notebooks/ 目录，按 01 → 04 顺序

# 方式二：命令行全部重跑（会把输出写回 .ipynb）
python scripts/run_notebooks.py
python scripts/run_notebooks.py 02      # 只跑第 2 个
```

## 三个约定

1. **每个 Notebook 的第一个代码单元格都是环境引导**：自动定位仓库根目录、注册 `src` 路径、统一中文字体。
   所以从 `notebooks/` 或仓库根目录启动都能跑。
2. **数据只生成一次**：`01` 首次运行会写出 `outputs/panel.csv`，后面三个直接读取；
   想从头复现就删掉 `outputs/` 再跑，或调用 `load_panel(ROOT, rebuild=True)`。
3. **仓库里提交的是"跑过并带输出"的版本**。GitHub 上直接打开就能看到表格和图表，
   不需要先运行——这是给面试官看的最低门槛。

## 常见问题

**图表中文变成方框？**
Notebook 里已设 `font.sans-serif = ["Microsoft YaHei", "SimHei", ...]`。
Linux/macOS 上如果没有这两个字体，改成 `Noto Sans CJK SC` 或 `PingFang SC` 即可。

**没有 Jupyter 内核？**
```bash
pip install ipykernel
python -m ipykernel install --user --name python3
```

**想换成真实投放数据？**
替换 `src/io.py` 里的 `load_panel()`：按 `docs/data-dictionary.md` 的字段表读你的日报表，
其余模块（`did.py` / `response.py` / `allocate.py`）不需要改动。
