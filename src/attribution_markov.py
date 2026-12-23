import duckdb
import numpy as np
import pandas as pd

con = duckdb.connect("data/attribution.duckdb", read_only=True)

journeys = con.execute("""
    SELECT string_agg(t.channel, '|' ORDER BY t.ts) AS path,
           c.user_id IS NOT NULL AS converted
    FROM touchpoints t
    LEFT JOIN conversions c ON c.user_id = t.user_id
    GROUP BY t.user_id, c.user_id
""").df()
truth = con.execute("SELECT * FROM channel_truth").df()
con.close()

channels = sorted({ch for p in journeys["path"] for ch in p.split("|")})
idx = {c: i for i, c in enumerate(channels)}
k = len(channels)
START, CONV, NULL = k, k + 1, k + 2  # state numbers
counts = np.zeros((k + 3, k + 3))

for path, converted in zip(journeys["path"], journeys["converted"]):
    states = [START] + [idx[c] for c in path.split("|")]
    states.append(CONV if converted else NULL)
    for a, b in zip(states[:-1], states[1:]):
        counts[a, b] += 1

P = counts / counts.sum(axis=1, keepdims=True).clip(min=1)


def conversion_prob(P):
    transient = list(range(k)) + [START]
    Q = P[np.ix_(transient, transient)]
    R = P[np.ix_(transient, [CONV])]
    probs = np.linalg.solve(np.eye(len(transient)) - Q, R)
    return probs[-1, 0]  # probability of converting from START


base = conversion_prob(P)
effects = {}
for c in channels:
    P2 = P.copy()
    P2[:, NULL] += P2[:, idx[c]]   # sends everything bound for c to "null"
    P2[:, idx[c]] = 0
    effects[c] = 1 - conversion_prob(P2) / base

result = pd.DataFrame({"channel": list(effects), "removal_effect": list(effects.values())})
result["markov_pct"] = 100 * result["removal_effect"] / result["removal_effect"].sum()
truth["truth_pct"] = 100 * truth["incremental_conversions"] / truth["incremental_conversions"].sum()
out = result.merge(truth[["channel", "truth_pct"]], on="channel").round(1)

print(f"Base conversion probability: {base:.4f}")
print(out.sort_values("truth_pct", ascending=False).to_string(index=False))
print(f"Markov MAE: {(out['markov_pct'] - out['truth_pct']).abs().mean():.2f} points")
out.to_csv("data/res_markov.csv", index=False)