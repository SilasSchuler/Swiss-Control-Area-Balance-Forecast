"""Scores. MAE in MW is the primary metric and the only one that chooses (search,
champion). Skill against the zero forecast, 1 - MAE / zero-forecast MAE on the
same rows, is reported next to it: it ranks models like the MAE on the same rows
and stays comparable across seasons, where the MAE level moves with the weather.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class NoRowsToScore(ValueError):
    """A score was asked for a window without a single measured quarter-hour."""


@dataclass(frozen=True)
class Score:
    mae: float
    zero_mae: float
    rows: int

    @property
    def skill(self) -> float:
        return 1 - self.mae / self.zero_mae


def score(actual: pd.Series, forecast: np.ndarray | pd.Series) -> Score:
    if len(actual) == 0:
        raise NoRowsToScore("no measured quarter-hours to score")
    error = np.abs(np.asarray(forecast, dtype=float) - actual.to_numpy(dtype=float))
    return Score(mae=float(error.mean()), zero_mae=float(actual.abs().mean()), rows=len(actual))


def mae_by(actual: pd.Series, forecasts: dict[str, np.ndarray], keys: pd.Index | np.ndarray) -> pd.DataFrame:
    """MAE per group (step of the horizon, week, ...) for each named forecast and
    the zero forecast, with the skill of each forecast against zero."""
    errors = pd.DataFrame({name: np.abs(np.asarray(f, dtype=float) - actual.to_numpy()) for name, f in forecasts.items()},
                          index=actual.index)
    errors["zero"] = actual.abs()
    table = errors.groupby(np.asarray(keys)).mean()
    for name in forecasts:
        table[f"skill_{name}"] = 1 - table[name] / table["zero"]
    table["rows"] = errors.groupby(np.asarray(keys)).size()
    return table
