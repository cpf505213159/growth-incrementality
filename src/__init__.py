"""渠道投放增量评估与预算分配。

模块划分：
    simulate  面板模拟器（唯一数据来源，含真值）
    io        统一数据装载
    stats     最小统计内核（双向固定效应 OLS + 聚类稳健标准误）
    did       地理实验 DID、平行趋势、事件研究
    response  adstock + 双对数 MMM + 边际回报
    allocate  等边际预算分配 + 用真值评估方案
    plots     图表输出
"""
