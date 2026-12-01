"""LightGBM settings and fitting.

`ModelSettings` holds everything that defines a model besides its data: six
LightGBM settings, the tree count and the half-life of the recency weights. The
weekly search (search.py) chooses them, the registry stores them with each
version, and the nightly job refits them on the newest data. The objective stays
l1: it minimises the absolute error, the project metric.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import lightgbm as lgb
import pandas as pd

from src.ingestion.transform import FEATURE_COLUMNS

from .periods import training_rows
from .weights import recency_weight

FEATURES = list(FEATURE_COLUMNS)
FIXED = {"objective": "l1", "subsample_freq": 1, "verbose": -1}
SEED = 42
_INT_SETTINGS = {"num_leaves", "min_child_samples", "n_estimators"}


class NoTrainingRows(ValueError):
    """No measured target lies before the training cutoff."""


@dataclass(frozen=True)
class ModelSettings:
    """Everything that defines a model besides its data."""

    learning_rate: float
    num_leaves: int
    min_child_samples: int
    subsample: float
    colsample_bytree: float
    reg_lambda: float
    n_estimators: int
    half_life_days: float | None = None   # None: no recency weights

    def lgbm_params(self, seed: int = SEED) -> dict:
        """Return the LightGBM constructor arguments for these settings."""
        params = asdict(self)
        params.pop("half_life_days")
        return {**FIXED, **params, "random_state": seed}

    def as_params(self) -> dict[str, str]:
        """String form for MLflow parameters and tags; from_params reads it back."""
        return {name: str(value) for name, value in asdict(self).items()}

    @classmethod
    def from_params(cls, params: Mapping[str, object]) -> ModelSettings:
        """Rebuild settings from their string form."""
        values = {}
        for name in cls.__dataclass_fields__:
            raw = params[name]
            if name == "half_life_days":
                values[name] = None if raw in (None, "None", "") else float(raw)
            elif name in _INT_SETTINGS:
                values[name] = int(float(raw))
            else:
                values[name] = float(raw)
        return cls(**values)


# The settings found with fixed values before any search (training_shifting_window.ipynb,
# section 6): the fallback when no champion exists and the reference in the seed check.
DEFAULT_SETTINGS = ModelSettings(
    learning_rate=0.03, num_leaves=31, min_child_samples=50,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=0.0, n_estimators=33, half_life_days=None,
)


def fit(settings: ModelSettings, features: pd.DataFrame, cutoff: pd.Timestamp, seed: int = SEED) -> lgb.LGBMRegressor:
    """Fit on every measured target up to the cutoff, weighted by age from the cutoff."""
    rows = training_rows(features, cutoff)
    if rows.empty:
        raise NoTrainingRows(f"no measured target up to {cutoff}")
    model = lgb.LGBMRegressor(**settings.lgbm_params(seed))
    return model.fit(
        rows[FEATURES], rows["target"],
        sample_weight=recency_weight(rows.index, cutoff, settings.half_life_days),
    )
