import duckdb

con = duckdb.connect("data/attribution.duckdb", read_only=True)

query = """
WITH conv_touches AS (
    SELECT t.user_id,
           t.channel,
           ROW_NUMBER() OVER (PARTITION BY t.user_id ORDER BY t.ts) AS pos,
           COUNT(*)     OVER (PARTITION BY t.user_id)               AS n,
           c.revenue
    FROM touchpoints t
    JOIN conversions c ON c.user_id = t.user_id
    WHERE t.ts <= c.ts
),
credit AS (
    SELECT channel,
           SUM(CASE WHEN pos = 1 THEN 1 ELSE 0 END) AS first_click,
           SUM(CASE WHEN pos = n THEN 1 ELSE 0 END) AS last_click,
           SUM(1.0 / n)                             AS linear
    FROM conv_touches
    GROUP BY channel
)
SELECT c.channel,
       ROUND(100.0 * c.first_click / SUM(c.first_click) OVER (), 1) AS first_pct,
       ROUND(100.0 * c.last_click  / SUM(c.last_click)  OVER (), 1) AS last_pct,
       ROUND(100.0 * c.linear      / SUM(c.linear)      OVER (), 1) AS linear_pct,
       ROUND(100.0 * t.incremental_conversions
             / SUM(t.incremental_conversions) OVER (), 1)           AS truth_pct
FROM credit c
JOIN channel_truth t ON t.channel = c.channel
ORDER BY truth_pct DESC
"""

totals = """
WITH conv_touches AS (
    SELECT t.user_id, t.channel,
           ROW_NUMBER() OVER (PARTITION BY t.user_id ORDER BY t.ts) AS pos,
           COUNT(*) OVER (PARTITION BY t.user_id) AS n,
           c.revenue
    FROM touchpoints t
    JOIN conversions c ON c.user_id = t.user_id
    WHERE t.ts <= c.ts
)
SELECT SUM(CASE WHEN pos = 1 THEN 1 ELSE 0 END) AS first_total,
       SUM(CASE WHEN pos = n THEN 1 ELSE 0 END) AS last_total,
       ROUND(SUM(1.0 / n), 2)                   AS linear_total,
       ROUND(SUM(CASE WHEN pos = n THEN revenue ELSE 0 END), 2) AS last_revenue_total
FROM conv_touches
"""

print(con.execute(query).df().to_string(index=False))
df = con.execute(query).df()
for method in ["first_pct", "last_pct", "linear_pct"]:
    mae = (df[method] - df["truth_pct"]).abs().mean()
    print(f"{method}: MAE = {mae:.2f} points")
print()
print(con.execute(totals).df().to_string(index=False))
df.to_csv("data/res_simple.csv", index=False)
con.close()
