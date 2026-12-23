"""Simulate marketing journeys with known channel effects."""
import duckdb
import numpy as np
import pandas as pd

SEED, N_USERS, MAX_TOUCHES = 42, 50_000, 8

CHANNELS = np.array(["paid_search", "organic_search", "social", "email", "display", "direct"])
# How likely each channel is for a low-intent and a high-intent user
MIX_LOW = np.array([0.10, 0.18, 0.30, 0.10, 0.27, 0.05])
MIX_HIGH = np.array([0.27, 0.20, 0.08, 0.18, 0.05, 0.22])
# True effect of one touch on the log-odds of buying. Direct has none on purpose.
EFFECT = np.array([0.30, 0.20, 0.25, 0.35, 0.10, 0.00])
COST = np.array([1.50, 0.00, 0.80, 0.10, 0.30, 0.00])  # per touch

rng = np.random.default_rng(SEED)

# Hidden intent drives both channel exposure and buying (a confounder)
intent = rng.beta(2, 5, N_USERS)
n_touches = np.minimum(1 + rng.poisson(1 + 3 * intent), MAX_TOUCHES)

probs = np.outer(1 - intent, MIX_LOW) + np.outer(intent, MIX_HIGH)
draws = rng.random((N_USERS, MAX_TOUCHES))
chan = (draws[:, :, None] > probs.cumsum(axis=1)[:, None, :]).sum(axis=2)
chan = np.minimum(chan, len(CHANNELS) - 1)
active = np.arange(MAX_TOUCHES) < n_touches[:, None]

buy_draw = rng.random(N_USERS)  # reused so counterfactuals are comparable


def converts(effects):
    lift = np.zeros(N_USERS)
    for i, effect in enumerate(effects):
        count = ((chan == i) & active).sum(axis=1)
        lift += effect * np.sqrt(count)  # diminishing returns
    logit = -4.2 + 4.0 * intent + lift
    return buy_draw < 1 / (1 + np.exp(-logit))


bought = converts(EFFECT)
# Save what the budget simulator needs
counts = np.column_stack([((chan == i) & active).sum(axis=1) for i in range(len(CHANNELS))])
exposure = pd.DataFrame(counts, columns=CHANNELS)
exposure.insert(0, "intent", intent.round(5))
exposure.to_csv("data/user_exposure.csv.gz", index=False)
pd.DataFrame({"channel": CHANNELS, "effect": EFFECT, "cost_per_touch": COST}).to_csv(
    "data/channel_params.csv", index=False)

# Ground truth: conversions lost when one channel's effect is switched off
truth = []
for i, name in enumerate(CHANNELS):
    without = EFFECT.copy()
    without[i] = 0
    truth.append((name, int(bought.sum() - converts(without).sum())))
truth = pd.DataFrame(truth, columns=["channel", "incremental_conversions"])

# Timestamps: a start date, then gaps between touches
start = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.uniform(0, 150, N_USERS), unit="D")
hours = rng.exponential(48, (N_USERS, MAX_TOUCHES)).cumsum(axis=1)

users, steps = np.nonzero(active)
touchpoints = pd.DataFrame({
    "user_id": users,
    "ts": (start[users] + pd.to_timedelta(hours[users, steps], unit="h")).round("s"),
    "channel": CHANNELS[chan[users, steps]],
    "cost": COST[chan[users, steps]],
})

buyers = np.flatnonzero(bought)
last_touch = touchpoints.groupby("user_id")["ts"].max()
conversions = pd.DataFrame({
    "user_id": buyers,
    "ts": (last_touch.loc[buyers] + pd.to_timedelta(rng.exponential(6, len(buyers)), unit="h")).dt.round("s").values,
    "revenue": rng.lognormal(4.0, 0.5, len(buyers)).round(2),
})

con = duckdb.connect("data/attribution.duckdb")
for name, df in [("touchpoints", touchpoints), ("conversions", conversions), ("channel_truth", truth)]:
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM df")

print(f"users={N_USERS:,} touches={len(touchpoints):,} "
      f"conversions={len(conversions):,} rate={bought.mean():.1%}")
print(truth.to_string(index=False))
print(con.execute("""
    WITH last AS (
        SELECT c.user_id, arg_max(t.channel, t.ts) AS channel
        FROM conversions c JOIN touchpoints t USING (user_id)
        WHERE t.ts <= c.ts GROUP BY c.user_id)
    SELECT channel, COUNT(*) AS last_click FROM last GROUP BY channel ORDER BY 2 DESC
""").df().to_string(index=False))
con.close()
# ---- Randomised holdout experiment ----
rng2 = np.random.default_rng(7)
rows = []
for i, name in enumerate(CHANNELS):
    exposed = np.flatnonzero(((chan == i) & active).any(axis=1))
    held = rng2.random(N_USERS) < 0.5            # random holdout assignment
    eff = EFFECT.copy()
    eff[i] = 0
    outcome = np.where(held, converts(eff), bought)
    treated = outcome[exposed][~held[exposed]].mean()
    control = outcome[exposed][held[exposed]].mean()
    rows.append((name, (treated - control) * len(exposed)))

est = pd.DataFrame(rows, columns=["channel", "est"]).merge(truth)
clipped = est["est"].clip(lower=0)
est["holdout_pct"] = 100 * clipped / clipped.sum()
est["truth_pct"] = 100 * est["incremental_conversions"] / est["incremental_conversions"].sum()
print(est.round(1).to_string(index=False))
print("Holdout MAE", (est["holdout_pct"] - est["truth_pct"]).abs().mean().round(2))
est.to_csv("data/res_holdout.csv", index=False)