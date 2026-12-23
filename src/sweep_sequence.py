from math import factorial

import numpy as np

N, T, CH = 50_000, 8, 6
MIX_LOW = np.array([0.10, 0.18, 0.30, 0.10, 0.27, 0.05])
MIX_HIGH = np.array([0.27, 0.20, 0.08, 0.18, 0.05, 0.22])
EFFECT = np.array([0.30, 0.20, 0.25, 0.35, 0.10, 0.00])
# (first channel, next channel, extra lift): social->email, display->paid_search
PAIRS = [(2, 3, 0.6), (4, 0, 0.6)]


def simulate(seed, seq):
    rng = np.random.default_rng(seed)
    intent = rng.beta(2, 5, N)
    n_t = np.minimum(1 + rng.poisson(1 + 3 * intent), T)
    probs = np.outer(1 - intent, MIX_LOW) + np.outer(intent, MIX_HIGH)
    draws = rng.random((N, T))
    chan = np.minimum((draws[:, :, None] > probs.cumsum(axis=1)[:, None, :]).sum(axis=2), CH - 1)
    active = np.arange(T) < n_t[:, None]
    u = rng.random(N)
    counts = np.stack([((chan == i) & active).sum(axis=1) for i in range(CH)], axis=1)
    has_pair = [((chan[:, :-1] == a) & (chan[:, 1:] == b) & active[:, 1:]).any(axis=1)
                for a, b, _ in PAIRS]

    def conv(alive):
        logit = -4.2 + 4.0 * intent + (EFFECT * alive * np.sqrt(counts)).sum(axis=1)
        if seq:
            for (a, b, w), h in zip(PAIRS, has_pair):
                logit = logit + w * alive[a] * alive[b] * h
        return u < 1 / (1 + np.exp(-logit))

    bought = conv(np.ones(CH))
    truth = np.array([bought.sum() - conv(np.where(np.arange(CH) == i, 0.0, 1.0)).sum()
                      for i in range(CH)], float)
    return chan, n_t, active, counts, bought, truth


def methods(chan, n_t, active, counts, bought):
    b = np.flatnonzero(bought)
    first = np.bincount(chan[b, 0], minlength=CH).astype(float)
    last = np.bincount(chan[b, n_t[b] - 1], minlength=CH).astype(float)
    lin = (counts[b] / n_t[b][:, None]).sum(axis=0)

    # Markov: states 0..5 channels, 6 start, 7 conversion, 8 null
    S, C, Z = CH, CH + 1, CH + 2
    M = np.zeros((CH + 3, CH + 3))
    np.add.at(M, (np.full(N, S), chan[:, 0]), 1)
    for t in range(T - 1):
        ok = active[:, t + 1]
        np.add.at(M, (chan[ok, t], chan[ok, t + 1]), 1)
    end = np.where(bought, C, Z)
    np.add.at(M, (chan[np.arange(N), n_t - 1], end), 1)
    P = M / M.sum(axis=1, keepdims=True).clip(min=1)

    def cp(P):
        tr = list(range(CH)) + [S]
        Q, R = P[np.ix_(tr, tr)], P[np.ix_(tr, [C])]
        return np.linalg.solve(np.eye(len(tr)) - Q, R)[-1, 0]

    base = cp(P)
    mk = np.zeros(CH)
    for c in range(CH):
        P2 = P.copy()
        P2[:, Z] += P2[:, c]
        P2[:, c] = 0
        mk[c] = 1 - cp(P2) / base

    # Shapley over channel sets
    mask = np.zeros(N, int)
    for i in range(CH):
        mask |= (((chan == i) & active).any(axis=1)).astype(int) << i
    byset = np.bincount(mask[bought], minlength=2 ** CH)
    val = np.array([byset[[m for m in range(2 ** CH) if m & ~s == 0]].sum()
                    for s in range(2 ** CH)])
    sh = np.zeros(CH)
    for c in range(CH):
        for s in range(2 ** CH):
            if s >> c & 1:
                continue
            r = bin(s).count("1")
            w = factorial(r) * factorial(CH - r - 1) / factorial(CH)
            sh[c] += w * (val[s | 1 << c] - val[s])
    return {"first": first, "last": last, "linear": lin, "markov": mk, "shapley": sh}


for seq in (False, True):
    rows = []
    for seed in (42, 1, 2):
        chan, n_t, active, counts, bought, truth = simulate(seed, seq)
        ts = 100 * truth / truth.sum()
        res = methods(chan, n_t, active, counts, bought)
        rows.append({k: np.abs(100 * v / v.sum() - ts).mean() for k, v in res.items()})
    avg = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
    print("WITH sequence effects   " if seq else "WITHOUT sequence effects",
          "  ".join(f"{k}={v:.2f}" for k, v in avg.items()))