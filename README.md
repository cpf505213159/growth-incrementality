# 渠道投放增量评估与预算分配

用**地理对照实验（DID）**校准末次点击报表，用**营销组合模型（MMM）**估出各渠道边际回报，
最后量化"按报表调预算"到底会亏多少。

一条命令跑完整个流程，四篇 Notebook 带真实输出，所有数字都能复现。

```bash
pip install -r requirements.txt
python scripts/run_all.py          # 跑完整流程，约 5 秒
python scripts/run_notebooks.py    # 重跑四篇 Notebook（带输出）
pytest tests -q                    # 单元测试
```

---

## 这个项目解决什么问题

运营按**末次点击 ROI** 分配预算：联盟导购 15.8×、品牌词 12.1×、短视频 6.6×，于是准备砍掉短视频转投联盟。

这个口径有两个结构性错误：

1. **把自然订单算到渠道头上**——用户本来就要搜品牌词、本来就会走返利站，末次点击把这些单都记成广告功劳；
2. **只看平均 ROI，不看边际 ROI**——一个渠道 ROI 高，往往是因为它已经收割完存量，继续加钱回报掉得最快。

**结论是反的**：报表里垫底的短视频，增量回报最高；报表里第一的联盟导购，增量回报最低。

| 结论 | 数值 |
|---|---|
| 停投信息流 6 周的日均订单损失 | **-80.8 单/日**（真值 -91.9，回收 **88%**） |
| 联盟导购 ROI 虚高 | 报表 15.8× → 增量 2.9×，**虚高 5.4 倍** |
| 按报表 ROI 分配预算的代价 | **-10.1%** 增量订单 |
| 运营原计划（砍短视频 40% 转投联盟） | -1.5% |
| 严格等边际再分配 | +0.4%（不显著） |

> 最后一行是刻意保留的：模型没能给出一个"更优"的分配方案，只比现状好 0.4%。
> **现有结构在总量上并没有大错，错的是"为什么这么分"的解释和考核口径。**

---

## 四篇 Notebook

按"从数据到结论"排列，每篇都能独立运行（共享 `src/` 模块，不复制实现）。
仓库里提交的是**跑过并带输出**的版本，GitHub 上直接打开就能看到表格与图表。

| Notebook | 章节 | 回答什么 |
|---|---|---|
| [01_data_and_eda](notebooks/01_data_and_eda.ipynb) | 数据读取 → 字段口径 → 质量检查 → 探索 → 可视化 | 报表与增量的差距有多大？ |
| [02_geo_experiment_did](notebooks/02_geo_experiment_did.ipynb) | 实验设计 → 朴素对比 → DID → 平行趋势 → 真值校验 | 停投信息流一天少多少单？ |
| [03_response_curve_mmm](notebooks/03_response_curve_mmm.ipynb) | 模型形式 → 训练集处理 → δ 选择 → 弹性 → 偏差评估 | 每个渠道的边际回报是多少？ |
| [04_budget_allocation](notebooks/04_budget_allocation.ipynb) | 等边际原则 → 五方案对比 → 真值评估 → 结论与局限 | 钱该怎么挪？挪错的代价是多少？ |

---

## 结果

### 报表 ROI 与增量 ROI 是两回事

![报表 ROI vs 增量 ROI](reports/figures/reported_vs_true_roi.svg)

报表把联盟导购抬到 15.8×，而它的增量 ROI 只有 2.9×。差异来自**泄漏率**：
联盟按 CPS 结算、用户本来就要买，返利站只是最后一跳。短视频泄漏率最低（1%），
所以在报表里"看起来最差"，实际增量回报最高。

### 地理实验：停投 6 周的真实代价

![DID 事件研究](reports/figures/did_event_study.svg)

| 估计量 | 日均订单效应 | 相对真值 |
|---|---:|---:|
| 朴素前后差（运营的算法） | -274.8 | 高估 3.0 倍 |
| 绝对量 DID | **+2.2** | 方向都错 |
| 对数 DID（本项目） | **-80.8** | 回收 88% |
| 真值 | -91.9 | — |

同一份数据、同一个 DID，**只因因变量取了对数，结论就从 +2 单变成 -81 单**。
原因是订单季节性是乘性的：大城市绝对波动天然更大，"各组绝对变化相同"这个平行趋势假设不成立。

### 边际回报决定预算去向

![边际 ROI](reports/figures/marginal_roi.svg)

| 渠道 | 平均 ROI | 边际 GMV ROI | 边际排序 |
|---|---:|---:|---:|
| 短视频 | 4.97× | 3.32× | 1 |
| 品牌词 SEM | 3.65× | 3.20× | 2 |
| 信息流 | 4.21× | 3.00× | 3 |
| 通用词 SEM | 3.70× | 2.88× | 4 |
| 联盟导购 | 2.95× | 2.26× | 5 |

### 五种分配方案的代价

![分配结构变化](reports/figures/allocation_shift.svg)

| 方案 | 日均增量订单 | 相对历史 |
|---|---:|---:|
| 历史分配 | 2,936 | — |
| 等边际再分配 | 2,948 | +0.4% |
| 跟随报表 ROI | 2,639 | **-10.1%** |
| 砍短视频 40% 转投联盟 | 2,891 | -1.5% |
| 平均分配 | 2,737 | -6.8% |

**这个项目最值钱的数字不是 +0.4%，而是 -10.1%**——它衡量的是"不做分析、直接照报表调"的成本。

---

## 数据说明

真实投放流水是公司内部数据，无法公开。本项目用种子化模拟器（`src/simulate.py`）生成面板数据，
**保留真值**用于验证方法估得准不准——这是本项目的核心方法价值，也是能算出"回收率 88%"的前提。

五个结构都对应真实投放业务：响应饱和、广告滞后（adstock）、自然订单与季节性、渠道排期差异、报表泄漏。
参数与字段定义见 [`docs/data-dictionary.md`](docs/data-dictionary.md)。

> **纪律**：`true_inc_orders` / `true_inc_cf` / `organic_orders` 三列在任何模型代码里都不出现，
> 只在评估环节使用。能拿到真值的人最容易犯的错，就是不知不觉把答案喂给模型。

换成真实数据只需改 `src/io.py` 里的 `load_panel()`，`did.py` / `response.py` / `allocate.py` 不需要动。

---

## 仓库结构

```
growth-incrementality/
├── README.md
├── LICENSE                     # 代码 MIT
├── LICENSE-CC-BY-4.0.md        # 文档与图表 CC BY 4.0
├── requirements.txt
├── notebooks/                  # 四篇 Notebook（带输出）+ 阅读说明
│   ├── README.md
│   ├── 01_data_and_eda.ipynb
│   ├── 02_geo_experiment_did.ipynb
│   ├── 03_response_curve_mmm.ipynb
│   └── 04_budget_allocation.ipynb
├── src/
│   ├── simulate.py             # 面板模拟器（唯一数据来源，含真值）
│   ├── io.py                   # 统一数据装载
│   ├── stats.py                # 双向固定效应 OLS + 聚类稳健标准误
│   ├── did.py                  # DID、平行趋势、事件研究
│   ├── response.py             # adstock + 双对数 MMM + 边际回报
│   ├── allocate.py             # 等边际分配 + 用真值评估方案
│   └── plots.py                # 图表（PNG + SVG）
├── scripts/
│   ├── run_all.py              # 一条命令跑完整流程
│   └── run_notebooks.py        # 重跑 Notebook 并写回输出
├── tests/test_core.py          # 4 个测试，覆盖三个易错实现
├── sql/channel_daily.sql       # 等价的数仓 SQL（含递归 CTE 实现 adstock）
├── docs/
│   ├── 01-project-brief.md     # 简历背景、目标、技能映射、面试讲法
│   └── data-dictionary.md      # 字段、口径、生成逻辑、数据质量
├── reports/
│   ├── analysis-report.md      # 完整分析报告
│   └── figures/*.svg           # 论文级矢量图
└── outputs/                    # 运行产物（CSV / JSON，不提交大文件）
```

---

## 环境

| 项 | 要求 |
|---|---|
| Python | 3.10+（开发环境 3.13） |
| 依赖 | pandas、numpy、matplotlib、jupyterlab、nbformat、nbclient、pytest |
| 建模依赖 | **无**——双向固定效应与聚类标准误用 numpy 手写，不依赖 statsmodels / sklearn |
| 中文字体 | Windows 自带微软雅黑；Linux/macOS 改成 Noto Sans CJK SC 或 PingFang SC |

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 方法上可复用的四条

1. **乘性季节下，DID 用对数而不是绝对量**——否则会估出反方向。
2. **adstock 口径必须在同一时间粒度上**——先算日度再加总到周，等于把滞后算了两次，δ 完全不可识别。
3. **实验窗口必须从 MMM 训练集剔除**——否则"花费≈0、订单只掉 7%"的极端点会把系数拉向 0。
4. **阈值按业务承接能力倒推，不按 F1 最优点**——模型参数首先是业务参数。

---

## 局限（和结论一起看）

| 局限 | 影响 |
|---|---|
| 数据由模拟器生成 | 方法可迁移，数字不代表任何真实平台 |
| 8 个城市做聚类 | 置信区间偏窄，真实项目建议 20+ 地理单元或 wild cluster bootstrap |
| MMM 的规模参数不可识别 | 预算分配只能做方向性参考，不能当最优解 |
| δ 识别偏弱 | SSE 在 0.1~0.3 之间几乎持平，边际 ROI 水平值有 12%~52% 偏差 |
| 停投仅 6 周 | 低估品牌词的长期资产效应 |

完整讨论见 [`reports/analysis-report.md`](reports/analysis-report.md)。

---

## 许可

- 代码：[MIT](LICENSE)
- 文档、图表、分析报告：[CC BY 4.0](LICENSE-CC-BY-4.0.md)

数据由本项目生成，不含第三方版权内容。

---

<p align="center">
  <sub>项目背景、技能映射与面试讲法见 <a href="docs/01-project-brief.md">docs/01-project-brief.md</a></sub>
</p>

## 真实公开数据集

本仓库在 `data/real/` 附带**真实公开数据集**（来源、许可与字段说明见 `data/real/SOURCES.md`）。
运行 `python src/real_data_analysis.py` 可基于真实数据复现统计概览，输出到 `outputs/real_metrics.json` 与 `reports/real-data-notes.md`。

> 说明：`data/`、`outputs/metrics.json` 中的主结果是脱敏/仿真案例，用于稳定演示方法论；`data/real/` 使用公开真实数据集验证同一套方法在真实数据上可运行。
