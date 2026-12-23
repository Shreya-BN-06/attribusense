import numpy as np

N, T, CH = 50_000, 8, 6
MIX_LOW = np.array([0.10, 0.18, 0.30, 0.10, 0.27, 0.05])
MIX_HIGH = np.array([0.27, 0.20, 0.08, 0.18, 0.05, 0.22])
EFFECT = np.array([0.30, 0.20, 0.25, 0.35, 0.10, 0.00])


def run(c, seed):
    rng = np.random.default_rng(seed)
    intent = rng.beta(2, 5, N)
    ie = c * intent + (1 - c) * intent.mean()   # c = confounding strength
    n_t = np.minimum(1 + rng.poisson(1 + 3 * ie), T)
    probs = np.outer(1 - ie, MIX_LOW) + np.outer(ie, MIX_HIGH)
    draws = rng.random((N, T))
    chan = np.minimum((draws[:, :, None] > probs.cumsum(axis=1)[:, None, :]).sum(axis=2), CH - 1)
    active = np.arange(T) < n_t[:, None]
    u = rng.random(N)
    counts = np.stack([((chan == i) & active).sum(axis=1) for i in range(CH)], axis=1)

    def conv(eff):
        logit = -4.2 + 4.0 * ie + (eff * np.sqrt(counts)).sum(axis=1)
        return u < 1 / (1 + np.exp(-logit))

    bought = conv(EFFECT)
    truth = np.array([bought.sum() - conv(np.where(np.arange(CH) == i, 0, EFFECT)).sum()
                      for i in range(CH)], float)
    tshare = 100 * truth / truth.sum()
    b = np.flatnonzero(bought)
    first = np.bincount(chan[b, 0], minlength=CH).astype(float)
    last = np.bincount(chan[b, n_t[b] - 1], minlength=CH).astype(float)
    lin = (counts[b] / n_t[b][:, None]).sum(axis=0)

    def mae(x):
        return np.abs(100 * x / x.sum() - tshare).mean()

    return mae(first), mae(last), mae(lin), bought.mean()


for c in [0, 0.25, 0.5, 0.75, 1.0]:
    r = np.mean([run(c, s) for s in (42, 1, 2)], axis=0)
    print(f"confounding={c:4.2f}  first={r[0]:.2f}  last={r[1]:.2f}  "
          f"linear={r[2]:.2f}  conv_rate={r[3]:.3f}")