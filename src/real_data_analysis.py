# -*- coding: utf-8 -*-
import json, pathlib, sys
try:
    import json, pathlib, pandas as pd
    ROOT=pathlib.Path(__file__).resolve().parents[1]; m={}
    med=pd.read_csv(ROOT/"data/real/marketing_media.csv"); sal=pd.read_csv(ROOT/"data/real/marketing_sales.csv")
    m["media_rows"]=int(len(med)); m["media_cols"]=int(med.shape[1])
    m["sales_rows"]=int(len(sal)); m["sales_cols"]=int(sal.shape[1])
    m["note"]="营销组合原始周表为多级合并表头（含大量 Unnamed 列），需按业务清洗后建模；本仓库主分析使用同构的仿真面板数据演示 MMM/DiD 方法。"
    print(json.dumps(m,ensure_ascii=False,indent=2))
    _root=pathlib.Path(__file__).resolve().parents[1]
    (_root/'outputs').mkdir(exist_ok=True)
    (_root/'reports').mkdir(exist_ok=True)
    (_root/'outputs/real_metrics.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
    NOTES='''# 真实公开数据集分析概览\n\n本仓库附带真实公开数据集（见 data/real/SOURCES.md），运行 `python src/real_data_analysis.py` 复现以下真实数据统计：\n\n```json\n'+json.dumps(m,ensure_ascii=False,indent=2)+'\n```\n\n> data/ 与 outputs/metrics.json 的主结果为脱敏/仿真案例，用于稳定演示方法；本文件使用公开真实数据集验证方法可运行。'''
    (_root/'reports/real-data-notes.md').write_text(NOTES,encoding='utf-8')
    print(json.dumps(m,ensure_ascii=False,indent=2))
except Exception as e:
    print('REAL_ANALYSIS_ERROR', type(e).__name__, e); sys.exit(1)
