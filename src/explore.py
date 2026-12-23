import duckdb

con = duckdb.connect("data/attribution.duckdb", read_only=True)

query = """
WITH paths AS (
    SELECT user_id, COUNT(*) AS touches
    FROM touchpoints
    GROUP BY user_id
)
SELECT p.touches,
       COUNT(*)                                    AS users,
       COUNT(c.user_id)                            AS conversions,
       ROUND(COUNT(c.user_id) * 1.0 / COUNT(*), 3) AS conv_rate
FROM paths p
LEFT JOIN conversions c ON c.user_id = p.user_id
GROUP BY p.touches
ORDER BY p.touches;
"""

print(con.execute(query).df().to_string(index=False))