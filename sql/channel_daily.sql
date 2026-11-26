-- 渠道投放日报：从原始流水汇总到「城市 × 渠道 × 日」
-- 方言：MySQL 8.0（递归 CTE + 窗口函数）。换 Hive/Spark 只需把 DATE_ADD 换成 date_add
--
-- 说明：模型训练用的是 Python，但真实环境里这一步通常由数仓完成。
-- 这里给出等价 SQL，方便核对口径——两边算出的数字必须一模一样。

WITH ad_spend AS (
    -- 投放流水：一条记录是一次扣费，需要先按城市×渠道×日聚合
    SELECT
        stat_date,
        city_id,
        channel_id,
        SUM(cost)                            AS spend,
        SUM(impression)                      AS impression,
        SUM(click)                           AS click
    FROM ods_ad_cost_detail
    WHERE stat_date BETWEEN '2024-01-01' AND '2025-12-28'
    GROUP BY stat_date, city_id, channel_id
),

orders AS (
    -- 订单：只算支付成功的单，退款单在另一个表里，不能在这里减
    SELECT
        DATE(paid_at)                        AS stat_date,
        city_id,
        COUNT(DISTINCT order_id)             AS orders,
        SUM(pay_amount)                      AS gmv
    FROM dwd_order_paid
    WHERE paid_at >= '2024-01-01'
    GROUP BY DATE(paid_at), city_id
),

joined AS (
    SELECT
        s.stat_date, s.city_id, s.channel_id,
        s.spend, s.click,
        COALESCE(o.orders, 0) AS city_orders   -- 注意：这是全城市订单，不是渠道归因单
    FROM ad_spend s
    LEFT JOIN orders o
           ON s.stat_date = o.stat_date AND s.city_id = o.city_id
),

with_adstock AS (
    -- adstock：A_t = S_t + δ·A_{t-1}，用递归 CTE 表达（δ 由模型网格搜索给出）
    SELECT
        stat_date, city_id, channel_id, spend, click, city_orders,
        spend AS adstock_spend,
        1      AS depth
    FROM (
        SELECT j.*,
               ROW_NUMBER() OVER (PARTITION BY city_id, channel_id ORDER BY stat_date) AS rn
        FROM joined j
    ) t
    WHERE rn = 1

    UNION ALL

    SELECT
        j.stat_date, j.city_id, j.channel_id, j.spend, j.click, j.city_orders,
        j.spend + 0.20 * w.adstock_spend AS adstock_spend,
        w.depth + 1
    FROM joined j
    JOIN with_adstock w
      ON  j.city_id    = w.city_id
      AND j.channel_id = w.channel_id
      AND j.stat_date  = DATE_ADD(w.stat_date, INTERVAL 1 DAY)
)

SELECT
    stat_date,
    city_id,
    channel_id,
    spend,
    click,
    city_orders,
    adstock_spend,
    -- 单次点击成本与千次曝光成本，用于和投放侧对账
    CASE WHEN click > 0 THEN spend / click END              AS cpc,
    -- 滚动 28 天花费，用来做「预算稳定性」监控
    SUM(spend) OVER (
        PARTITION BY city_id, channel_id
        ORDER BY stat_date
        ROWS BETWEEN 27 PRECEDING AND CURRENT ROW
    )                                                        AS spend_28d
FROM with_adstock
ORDER BY city_id, channel_id, stat_date;
