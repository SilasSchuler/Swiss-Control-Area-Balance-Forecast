"""Tests for src/training: periods, recency weights, scores, the champion rule,
the fold curve of the search, and that a fit never sees targets after its cutoff."""

from dataclasses import replace
from datetime import date

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.distributions import FloatDistribution, IntDistribution

from src.ingestion.transform import build_features
from src.training.inputs import OutdatedFeatureSnapshot, features_hash, require_feature_columns
from src.training.evaluation import NoRowsToScore, Score, mae_by, score, score_available
from src.training.models import DEFAULT_SETTINGS, FEATURES, ModelSettings, fit
from src.training.periods import (
    N_FOLDS, Window, scoring_rows, splits, train_cutoff, training_rows,
)
from src.training.promotion import PromotionPolicy, ScoresNotComparable
from src.ingestion.transform import HORIZON_STEPS
from src.training.nightly import ForecastRowsMissing, forecast_rows
from src.training.search import choose_kept, mean_curve_min, narrowed
from src.training.weights import recency_weight

UTC = "UTC"


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# --- periods

def test_train_cutoff_is_2245_the_day_before():
    """The newest value known at the 23:20 issue time is 22:45 on the day before."""
    assert train_cutoff(ts("2026-11-29")) == ts("2026-11-28 22:45")


@pytest.mark.parametrize(
    ("as_of", "start", "end"),
    [
        (date(2026, 11, 29), "2026-10-29", "2026-11-29"),
        (date(2026, 12, 1), "2026-11-01", "2026-12-01"),
        (date(2026, 3, 31), "2026-02-28", "2026-03-31"),   # no 31.02: the offset clamps
    ],
)
def test_holdout_is_the_last_whole_month_before_the_as_of_day(as_of, start, end):
    """The test window is the rolling month ending the day before the as-of day (29.11. gives 29.10. to 28.11.)."""
    assert splits(as_of).test == Window(ts(start), ts(end))


def test_folds_are_five_contiguous_months_right_before_the_test_month():
    periods = splits(date(2026, 11, 29))
    windows = periods.validation
    assert len(windows) == N_FOLDS
    assert windows[-1].end == periods.test.start
    assert windows[0].start == ts("2026-05-29")
    for earlier, later in zip(windows, windows[1:]):
        assert earlier.end == later.start, "gap or overlap between folds"
    for w in windows:
        assert w.start == w.start.normalize() and w.end == w.end.normalize(), "fold not on whole days"
        assert w.cutoff < w.start, "a fold trains past its own start"


def frame(index: pd.DatetimeIndex, target, lags=0.0) -> pd.DataFrame:
    return pd.DataFrame({"target": target, "imbalance_lag192": lags, "imbalance_lag672": lags}, index=index)


def test_training_rows_stop_at_the_cutoff_and_skip_missing_targets():
    index = pd.date_range("2026-01-01 22:00", periods=8, freq="15min", tz="UTC")
    target = [1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    rows = training_rows(frame(index, target), ts("2026-01-01 22:45"))
    assert list(rows.index) == [ts("2026-01-01 22:00"), ts("2026-01-01 22:30"), ts("2026-01-01 22:45")]


def test_scoring_rows_exclude_the_end_and_rows_without_lags():
    index = pd.date_range("2026-01-01 23:30", periods=4, freq="15min", tz="UTC")   # 23:30 .. 00:15
    data = frame(index, [1.0, 1.0, 1.0, 1.0])
    data.loc[ts("2026-01-01 23:45"), "imbalance_lag672"] = np.nan
    rows = scoring_rows(data, Window(ts("2026-01-01"), ts("2026-01-02")))
    assert list(rows.index) == [ts("2026-01-01 23:30")]


# --- recency weights

def test_recency_weight_halves_every_half_life_and_has_mean_one():
    cutoff = ts("2026-01-31")
    index = pd.DatetimeIndex([cutoff - pd.Timedelta(days=d) for d in (60, 30, 0)])
    w = recency_weight(index, cutoff, 30)
    assert w[2] / w[1] == pytest.approx(2) and w[1] / w[0] == pytest.approx(2)
    assert w.mean() == pytest.approx(1)


def test_recency_weight_without_half_life_returns_none():
    """A half-life of None means no recency weighting."""
    assert recency_weight(pd.DatetimeIndex([ts("2026-01-01")]), ts("2026-01-02"), None) is None


@pytest.mark.parametrize("half_life", [0, -5])
def test_recency_weight_refuses_a_non_positive_half_life(half_life):
    """A half-life must be positive."""
    with pytest.raises(ValueError):
        recency_weight(pd.DatetimeIndex([ts("2026-01-01")]), ts("2026-01-02"), half_life)


# --- scores

def test_score_mae_zero_mae_and_skill():
    actual = pd.Series([10.0, -10.0, 20.0, -20.0])
    s = score(actual, np.array([5.0, -5.0, 10.0, -10.0]))
    assert (s.mae, s.zero_mae, s.rows) == (7.5, 15.0, 4)
    assert s.skill == pytest.approx(0.5)
    assert score(actual, np.zeros(4)).skill == 0


def test_score_refuses_an_empty_window():
    with pytest.raises(NoRowsToScore):
        score(pd.Series([], dtype=float), np.array([]))


# --- champion rule

ZERO = 60.0


def score_of(mae: float, rows: int = 100, zero: float = ZERO) -> Score:
    return Score(mae=mae, zero_mae=zero, rows=rows)


@pytest.mark.parametrize(
    ("candidate", "champion", "promote"),
    [
        (score_of(59.0), None, True),    # first run: champion whatever its score
        (score_of(70.0), None, True),
        (score_of(58.0), score_of(59.0), True),  # beats the champion, skill 3.3 %
        (score_of(59.0), score_of(58.0), False), # worse than the champion
        (score_of(58.0), score_of(58.0), False), # equal MAE is not better
        (score_of(59.5), score_of(60.0), False), # beats the champion, skill 0.8 % below 1 %
        (score_of(59.4), score_of(65.0), True),  # skill exactly 1 %
    ],
)
def test_promotion_policy(candidate, champion, promote):
    assert PromotionPolicy(skill_min=0.01).decide(candidate, champion).promote is promote


@pytest.mark.parametrize(
    ("candidate", "champion"),
    [
        (score_of(50.0, rows=100), score_of(55.0, rows=99)),   # different rows
        (score_of(50.0, zero=60.0), score_of(55.0, zero=61.0)),                    # different zero MAE
    ],
)
def test_promotion_policy_refuses_scores_that_are_not_comparable(candidate, champion):
    """Scores on different rows or with a different zero MAE cannot be compared."""
    with pytest.raises(ScoresNotComparable):
        PromotionPolicy().decide(candidate, champion)


# --- search: one tree count for all folds

def test_mean_curve_min_uses_only_tree_counts_every_fold_reached():
    """Fold A keeps improving, fold B stopped early after its best point. Holding B
    at its last value (6) would pick 5 trees at 4.0; the honest answer only looks
    at the 3 counts both folds reached and picks 2 trees at 6.0. Scoring each fold
    at its own best count would claim (2 + 4) / 2 = 3.0."""
    fold_a = [10.0, 8.0, 6.0, 4.0, 2.0]
    fold_b = [5.0, 4.0, 6.0]
    assert mean_curve_min([fold_a, fold_b]) == (6.0, 2)


# --- models

@pytest.mark.parametrize(
    "settings",
    [DEFAULT_SETTINGS, replace(DEFAULT_SETTINGS, half_life_days=128.3, n_estimators=84)],
)
def test_settings_round_trip_through_mlflow_strings(settings):
    """Settings logged as MLflow params read back equal."""
    assert ModelSettings.from_params(settings.as_params()) == settings


def test_lgbm_params_use_l1_the_seed_and_no_half_life():
    """LightGBM gets the L1 objective and the seed, and never the recency half-life."""
    params = DEFAULT_SETTINGS.lgbm_params(seed=7)
    assert params["objective"] == "l1" and params["random_state"] == 7 and "half_life_days" not in params


def synthetic_features(days: int = 40) -> pd.DataFrame:
    grid = pd.date_range("2026-01-01", periods=96 * days, freq="15min", tz="UTC", name="ts_utc")
    rng = np.random.default_rng(0)
    clean = pd.DataFrame({"imbalance": rng.normal(0, 50, len(grid)), "price": rng.normal(80, 10, len(grid))}, index=grid)
    return build_features(clean)


@pytest.mark.parametrize("half_life", [None, 30.0])
def test_fit_never_sees_targets_after_the_cutoff(half_life):
    """Targets after the cutoff are set to 1e6. A model that trained on any of them
    would forecast far above the real level of about ±50 MW."""
    features = synthetic_features()
    cutoff = ts("2026-01-30 22:45")
    poisoned = features.copy()
    poisoned.loc[poisoned.index > cutoff, "target"] = 1e6
    settings = replace(DEFAULT_SETTINGS, n_estimators=20, half_life_days=half_life)
    model = fit(settings, poisoned, cutoff)
    forecast = model.predict(poisoned.loc[poisoned.index > cutoff, FEATURES])
    assert np.abs(forecast).max() < 1_000


def test_snapshot_from_an_older_transform_is_refused():
    current = pd.DataFrame(columns=["target", *FEATURES])
    require_feature_columns(date(2026, 12, 1), current)
    with pytest.raises(OutdatedFeatureSnapshot, match="imbalance_lag96"):
        require_feature_columns(date(2026, 11, 29), current.drop(columns=["imbalance_lag96"]))
