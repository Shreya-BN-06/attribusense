import duckdb

con = duckdb.connect("data/attribution.duckdb")

con.execute("""
CREATE OR REPLACE TABLE ga4_sessions AS
SELECT *
FROM read_csv(
    'data/ga4_sessions.csv',
    header = true,
    columns = {
        'user_pseudo_id': 'VARCHAR',
        'session_id':     'BIGINT',
        'session_ts':     'BIGINT',
        'source':         'VARCHAR',
        'medium':         'VARCHAR',
        'purchased':      'BOOLEAN',
        'revenue':        'DOUBLE'
    }
)
""")

print(con.execute("""
    SELECT COUNT(*)                                   AS sessions,
           COUNT(DISTINCT user_pseudo_id)             AS users,
           COUNT(*) FILTER (WHERE purchased)          AS purchase_sessions,
           COUNT(*) FILTER (WHERE source IS NULL)     AS no_source,
           ROUND(SUM(revenue), 2)                     AS revenue
    FROM ga4_sessions
""").df().to_string(index=False))

print()
print(con.execute("""
    SELECT COALESCE(source, '(missing)') AS source,
           COALESCE(medium, '(missing)') AS medium,
           COUNT(*) AS sessions
    FROM ga4_sessions
    GROUP BY 1, 2
    ORDER BY sessions DESC
    LIMIT 25
""").df().to_string(index=False))
con.close()