"""Training and evaluation periods, on whole UTC days.

The forecast for day X is issued at 23:20 UTC the day before and sees values up
to 22:45 (transform.py), so a model that forecasts X trains on targets up to
22:45 the day before X (`train_cutoff`). The test month (`holdout_window`) is the
last whole month before the as-of day, which is still running; the folds are the
one-month blocks before it. notebooks/training_shifting_window.ipynb shows why the periods sit this
close to the newest data, and that no longer gap is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.ingestion.transform import LAGS, LAST_KNOWN_UTC

N_FOLDS = 5
LAG_COLUMNS = tuple(f"imbalance_lag{lag}" for lag in LAGS)


def day_start(day: date) -> pd.Timestamp:
    return pd.Timestamp(day.isoformat(), tz="UTC")


def train_cutoff(first_forecast_day: pd.Timestamp) -> pd.Timestamp:
    """Newest target a model may train on when it forecasts `first_forecast_day`."""
    return first_forecast_day - pd.Timedelta(days=1) + pd.Timedelta(f"{LAST_KNOWN_UTC}:00")


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp   # 00:00 UTC, first quarter-hour scored
    end: pd.Timestamp     # 00:00 UTC, first quarter-hour after the window

    @property
    def cutoff(self) -> pd.Timestamp:
        return train_cutoff(self.start)

    def label(self) -> str:
        last_day = self.end - pd.Timedelta(days=1)
        return f"{self.start:%d.%m.%Y} to {last_day:%d.%m.%Y}"


# Not named test_*: pytest would collect it from any test module that imports it.
def holdout_window(as_of: date) -> Window:
    """The test month: the last whole month before the as-of day."""
    end = day_start(as_of)
    return Window(end - pd.DateOffset(months=1), end)


def folds(holdout: Window, n: int = N_FOLDS) -> list[Window]:
    """The n one-month blocks right before the test month, oldest first."""
    starts = [holdout.start - pd.DateOffset(months=k) for k in range(n, 0, -1)]
    return [Window(start, end) for start, end in zip(starts, [*starts[1:], holdout.start])]


def training_rows(features: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Rows with a measured target up to the cutoff. Lags may be NaN; LightGBM handles that."""
    return features[features["target"].notna() & (features.index <= cutoff)]


def window_rows(features: pd.DataFrame, window: Window) -> pd.DataFrame:
    """The rows every model is scored on: target and both persistence lags present
    (the rule in src/ingestion/baseline.py), inside the window."""
    inside = features[(features.index >= window.start) & (features.index < window.end)]
    return inside.dropna(subset=["target", *LAG_COLUMNS])
