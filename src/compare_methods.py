import itertools
import sys
from math import factorial

import duckdb
import numpy as np
import pandas as pd

db = sys.argv[1] if len(sys.argv) > 1 else "data/attribution.duckdb"
con = duckdb.connect(db, read_only=True)
touches = con.execute(
    "SELECT user_id, channel FROM touchpoints ORDER BY user_id, ts").df()
buyers = set(con.execute("SELECT user_id FROM conversions").df()["user_id"])
try:
    truth = con.execute("SELECT * FROM channel_truth").df()
except duckdb.CatalogException:
    truth = None
con.close()

paths = touches.groupby("user_id")["channel"].agg(list)
converted = paths.index.isin(buyers)
channels = sorted(touches["channel"].unique())
idx = {c: i for i, c in enumerate(channels)}
k = len(channels)

# ---- first-click, last-click, linear ----
first = dict.fromkeys(channels, 0.0)
last = dict.fromkeys(channels, 0.0)
linear = dict.fromkeys(channels, 0.0)
for p, conv in zip(paths, converted):
    if conv:
        first[p[0]] += 1
        last[p[-1]] += 1
        for c in p:
            linear[c] += 1 / len(p)

# ---- Markov removal effect ----
START, CONV, NULL = k, k + 1, k + 2
counts = np.zeros((k + 3, k + 3))
for p, conv in zip(paths, converted):
    states = [START] + [idx[c] for c in p] + [CONV if conv else NULL]
    for a, b in zip(states[:-1], states[1:]):
        counts[a, b] += 1
P = counts / counts.sum(axis=1, keepdims=True).clip(min=1)


def conversion_prob(P):
    transient = list(range(k)) + [START]
    Q = P[np.ix_(transient, transient)]
    R = P[np.ix_(transient, [CONV])]
    return np.linalg.solve(np.eye(len(transient)) - Q, R)[-1, 0]


base = conversion_prob(P)
removal = {}
for c in channels:
    P2 = P.copy()
    P2[:, NULL] += P2[:, idx[c]]
    P2[:, idx[c]] = 0
    removal[c] = 1 - conversion_prob(P2) / base

# ---- Shapley ----
exact = {}
for p, conv in zip(paths, converted):
    key = frozenset(p)
    exact[key] = exact.get(key, 0) + int(conv)
value = {}
for r in range(k + 1):
    for combo in itertools.combinations(channels, r):
        s = frozenset(combo)
        value[s] = sum(v for key, v in exact.items() if key <= s)
shapley = {}
for c in channels:
    others = [x for x in channels if x != c]
    total = 0.0
    for r in range(len(others) + 1):
        w = factorial(r) * factorial(k - r - 1) / factorial(k)
        for combo in itertools.combinations(others, r):
            s = frozenset(combo)
            total += w * (value[s | {c}] - value[s])
    shapley[c] = total


def pct(d):
    s = sum(d.values())
    return pd.Series({c: 100 * d[c] / s for c in channels})


out = pd.DataFrame({
    "first_pct": pct(first), "last_pct": pct(last), "linear_pct": pct(linear),
    "markov_pct": pct(removal), "shapley_pct": pct(shapley),
})
out.index.name = "channel"
if truth is not None:
    t = truth.set_index("channel")["incremental_conversions"]
    out["truth_pct"] = 100 * t / t.sum()

n_conv = int(converted.sum())
multi = sum(1 for p, c in zip(paths, converted) if c and len(p) >= 2)
multi_ch = sum(1 for p, c in zip(paths, converted) if c and len(set(p)) >= 2)
print(f"database: {db}")
print(f"users={len(paths):,} conversions={n_conv:,}")
print(f"converters with 2+ touches: {multi:,} ({100 * multi / n_conv:.1f}%)")
print(f"converters with 2+ different channels: {multi_ch:,} ({100 * multi_ch / n_conv:.1f}%)")
print()
print(out.round(1).reset_index().to_string(index=False))
print()
methods = ["first_pct", "last_pct", "linear_pct", "markov_pct", "shapley_pct"]
spread = (out[methods].max(axis=1) - out[methods].min(axis=1)).round(1)
print("Gap between highest and lowest method, per channel (points):")
print(spread.to_string())
out.reset_index().to_csv(f"{db.replace('.duckdb', '')}_methods.csv", index=False)