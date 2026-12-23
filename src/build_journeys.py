import duckdb

con = duckdb.connect("data/attribution.duckdb")

con.execute("""
CREATE OR REPLACE TABLE journeys AS
SELECT t.user_id,
       string_agg(t.channel, ' > ' ORDER BY t.ts) AS path,
       COUNT(*)                                   AS n_touches,
       c.user_id IS NOT NULL                      AS converted,
       COALESCE(MAX(c.revenue), 0)                AS revenue,
       SUM(t.cost)                                AS total_cost
FROM touchpoints t
LEFT JOIN conversions c ON c.user_id = t.user_id
WHERE c.ts IS NULL OR t.ts <= c.ts
GROUP BY t.user_id, c.user_id
""")

print(con.execute("""
    SELECT COUNT(*) AS users, SUM(converted::INT) AS conversions,
           ROUND(SUM(revenue), 2) AS revenue
    FROM journeys
""").df().to_string(index=False))
con.close()