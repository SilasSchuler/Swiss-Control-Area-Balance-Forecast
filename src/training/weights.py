"""Recency weights: recent days count more in the fit.

Each row's weight halves every `half_life_days` days of age, counted back from
the training cutoff. LightGBM multiplies each row's gradient and hessian by its
weight, so the l1 starting value (the weighted median), the split gains and the
leaf values lean towards recent days. The weights are scaled to a mean of 1, so
reg_lambda and min_child_weight keep the scale they have without weights.
Scoring stays unweighted. notebooks/training_shifting_window.ipynb, sections 7, 8
and 10, shows the effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def recency_weight(index: pd.DatetimeIndex, cutoff: pd.Timestamp, half_life_days: float | None) -> np.ndarray | None:
    """None for no weighting, which LightGBM reads as weight 1 for every row."""
    if half_life_days is None:
        return None
    if half_life_days <= 0:
        raise ValueError(f"half_life_days must be positive, got {half_life_days}")
    age_days = (cutoff - index).total_seconds().to_numpy() / 86_400
    weight = 0.5 ** (age_days / half_life_days)
    return weight / weight.mean()
