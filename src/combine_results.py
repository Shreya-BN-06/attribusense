import pandas as pd

simple = pd.read_csv("data/res_simple.csv")
markov = pd.read_csv("data/res_markov.csv")[["channel", "markov_pct"]]
shapley = pd.read_csv("data/res_shapley.csv")[["channel", "shapley_pct"]]
holdout = pd.read_csv("data/res_holdout.csv")[["channel", "holdout_pct"]]

results = (simple.merge(markov, on="channel")
                 .merge(shapley, on="channel")
                 .merge(holdout, on="channel"))

methods = ["first_pct", "last_pct", "linear_pct", "markov_pct",
           "shapley_pct", "holdout_pct"]
results = results[["channel"] + methods + ["truth_pct"]]
results.to_csv("data/results.csv", index=False)

print(results.round(1).to_string(index=False))
print()
for m in methods:
    print(f"{m}: MAE = {(results[m] - results['truth_pct']).abs().mean():.2f}")