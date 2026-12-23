import numpy as np

BASE, INTENT_COEF = -4.2, 4.0   # same constants as generate_data.py


def expected_conversions(exposure, effects, multipliers):
    """Expected conversions if each channel's touches are scaled by its multiplier."""
    logit = BASE + INTENT_COEF * exposure["intent"].to_numpy()
    for channel, effect in effects.items():
        count = exposure[channel].to_numpy() * multipliers.get(channel, 1.0)
        logit = logit + effect * np.sqrt(count)
    return float((1 / (1 + np.exp(-logit))).sum())