import sys

import duckdb

version = sys.argv[1] if len(sys.argv) > 1 else "drop"
if version not in ("drop", "unknown"):
    sys.exit("Usage: python src/build_ga4_journeys.py [drop|unknown]")

con = duckdb.connect(f"data/ga4_{version}.duckdb")
con.execute("ATTACH 'data/attribution.duckdb' AS src (READ_ONLY)")

# 1. Give every session a channel
con.execute("""
CREATE OR REPLACE TABLE sessions AS
SELECT user_pseudo_id AS user_id,
       to_timestamp(session_ts / 1000000.0) AS ts,
       purchased,
       revenue,
       CASE
         WHEN source IS NULL OR source IN ('<Other>', '(data deleted)')
              OR medium IN ('<Other>', '(data deleted)')          THEN 'unknown'
         WHEN source LIKE '%googlemerchandisestore.com'
              OR source = 'analytics.google.com'                  THEN 'internal'
         WHEN source = '(direct)'                                 THEN 'direct'
         WHEN medium = 'cpc'                                      THEN 'paid_search'
         WHEN medium = 'organic'                                  THEN 'organic_search'
         ELSE 'other_referral'
       END AS channel
FROM src.ga4_sessions
""")

# 2. Conversions: each buyer's first purchase session, whatever its channel
con.execute("""
CREATE OR REPLACE TABLE conversions AS
SELECT user_id, ts, revenue
FROM (
    SELECT user_id, ts, revenue,
           ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ts) AS rn
    FROM sessions WHERE purchased
)
WHERE rn = 1
""")

# 3. Touches: sessions with a usable channel, up to the first purchase
keep = "channel NOT IN ('unknown', 'internal')" if version == "drop" else "channel <> 'internal'"
con.execute(f"""
CREATE OR REPLACE TABLE touchpoints AS
SELECT s.user_id, s.ts, s.channel, 0.0 AS cost
FROM sessions s
LEFT JOIN conversions c USING (user_id)
WHERE {keep} AND (c.ts IS NULL OR s.ts <= c.ts)
""")

# 4. Buyers with no touch at all cannot be attributed: remove them
con.execute("""
CREATE OR REPLACE TABLE conversions AS
SELECT * FROM conversions
WHERE user_id IN (SELECT user_id FROM touchpoints)
""")

print(f"version: {version}")
print(con.execute("""
    SELECT (SELECT COUNT(DISTINCT user_id) FROM touchpoints) AS users,
           (SELECT COUNT(*) FROM touchpoints)                AS touches,
           (SELECT COUNT(*) FROM conversions)                AS conversions
""").df().to_string(index=False))
print()
print(con.execute("""
    SELECT channel, COUNT(*) AS touches
    FROM touchpoints GROUP BY channel ORDER BY touches DESC
""").df().to_string(index=False))
con.close()