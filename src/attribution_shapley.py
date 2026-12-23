import itertools
from math import factorial

import duckdb
import pandas as pd

con = duckdb.connect("data/attribution.duckdb", read_only=True)
journeys = con.execute("""
    SELECT string_agg(DISTINCT t.channel, '|' ORDER BY t.channel) AS chans,
           c.user_id IS NOT NULL AS converted
    FROM touchpoints t
    LEFT JOIN conversions c ON c.user_id = t.user_id
    GROUP BY t.user_id, c.user_id
""").df()
truth = con.execute("SELECT * FROM channel_truth").df()
con.close()

channels = sorted({ch for s in journeys["chans"] for ch in s.split("|")})
n = len(channels)

# conversions for each exact set of channels
exact = {}
for chans, conv in zip(journeys["chans"], journeys["converted"]):
    key = frozenset(chans.split("|"))
    exact[key] = exact.get(key, 0) + int(conv)

# value of a group = conversions from journeys using only those channels
value = {}
for r in range(n + 1):
    for combo in itertools.combinations(channels, r):
        s = frozenset(combo)
        value[s] = sum(v for key, v in exact.items() if key <= s)

shapley = {}
for c in channels:
    others = [x for x in channels if x != c]
    total = 0.0
    for r in range(len(others) + 1):
        weight = factorial(r) * factorial(n - r - 1) / factorial(n)
        for combo in itertools.combinations(others, r):
            s = frozenset(combo)
            total += weight * (value[s | {c}] - value[s])
    shapley[c] = total

result = pd.DataFrame({"channel": list(shapley), "shapley": list(shapley.values())})
result["shapley_pct"] = 100 * result["shapley"] / result["shapley"].sum()
truth["truth_pct"] = 100 * truth["incremental_conversions"] / truth["incremental_conversions"].sum()
out = result.merge(truth[["channel", "truth_pct"]], on="channel").round(1)

print(f"Total credit: {result['shapley'].sum():.0f} (should be 4573)")
print(out.sort_values("truth_pct", ascending=False).to_string(index=False))
print(f"Shapley MAE: {(out['shapley_pct'] - out['truth_pct']).abs().mean():.2f} points")
out.to_csv("data/res_shapley.csv", index=False)