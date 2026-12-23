import duckdb
import pandas as pd

con = duckdb.connect("data/attribution.duckdb", read_only=True)
cost = con.execute(
    "SELECT channel, SUM(cost) AS cost FROM touchpoints GROUP BY channel"
).df().set_index("channel")["cost"]
truth = con.execute("SELECT * FROM channel_truth").df().set_index("channel")["incremental_conversions"]
total_conv = con.execute("SELECT COUNT(*) FROM conversions").fetchone()[0]
con.close()

shares = pd.read_csv("data/results.csv").set_index("channel")
paid = cost[cost > 0].index          # free channels have no cost per conversion
methods = ["first_pct", "last_pct", "linear_pct", "markov_pct", "shapley_pct"]

out = pd.DataFrame({"spend": cost[paid]})
for m in methods:
    credited = shares.loc[paid, m] / 100 * total_conv
    out[m.replace("_pct", "")] = cost[paid] / credited
out["true"] = cost[paid] / truth[paid]
out["true_vs_last_click"] = out["true"] / out["last"]
out = out.sort_values("true")
out.round(2).to_csv("data/budget.csv")

print(f"Total conversions: {total_conv:,}   Truly incremental: {truth.sum():,}")
print(out.round(2).to_string())