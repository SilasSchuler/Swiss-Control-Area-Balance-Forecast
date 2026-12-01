"""Weekly training: search the settings, test them on the last month, register the
model and apply the champion rule.

    uv run python -m src.training.weekly [--as-of YYYY-MM-DD] [--budget-minutes 20] [--no-mlflow]

1. Load the newest feature snapshot up to the as-of day (the feature store).
2. Test window = the rolling month ending the day before the snapshot day; folds = the five
   months before it (periods.py).
3. Bayesian search on the folds within the time budget (search.py).
4. Fit the chosen settings and the champion's settings up to the test month and
   score both on it, next to the zero forecast and persistence (same rows).
5. PromotionPolicy decides; MLflow gets the run, a new registered version and,
   if promoted, the champion alias.

Exit code 0 also when the model is not promoted: that is a decision, not a failure.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from .evaluation import Score, mae_by, score
from .inputs import features_hash, git_commit, newest_snapshot
from .models import FEATURES, ModelSettings, fit
from .periods import Splits, Window, scoring_rows, splits
from .promotion import PromotionPolicy
from .registry import MODEL_NAME, Champion, TEST_SCORES, open_registry
from .search import SearchResult, search

DEFAULT_BUDGET_MINUTES = 20   # runs once a week, so it can spend more than the nightly job


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--as-of", type=date.fromisoformat, default=None, help="run date (UTC), default today")
    p.add_argument("--budget-minutes", type=float, default=DEFAULT_BUDGET_MINUTES, help="time budget of the search")
    p.add_argument("--no-mlflow", action="store_true", help="log and register nothing (no tracking server needed)")
    return p.parse_args(argv)


def _test_forecasts(features: pd.DataFrame, test_rows: pd.DataFrame, cutoff: pd.Timestamp,
                    candidate_settings: ModelSettings, champion: Champion | None):
    """Fit the candidate (and the champion) up to `cutoff` and forecast the test rows next to the lag baselines."""
    candidate_model = fit(candidate_settings, features, cutoff)
    forecasts = {"candidate": candidate_model.predict(test_rows[FEATURES])}
    if champion is not None:
        forecasts["champion"] = fit(champion.settings, features, cutoff).predict(test_rows[FEATURES])
    forecasts |= {"lag192": test_rows["imbalance_lag192"].to_numpy(), "lag672": test_rows["imbalance_lag672"].to_numpy()}
    return candidate_model, forecasts


def _week_start(index: pd.DatetimeIndex) -> pd.Index:
    """The Monday of each timestamp's week as YYYY-MM-DD."""
    return (index.normalize() - pd.to_timedelta(index.dayofweek, unit="D")).strftime("%Y-%m-%d")


def _test_tables(actual: pd.Series, forecasts: dict[str, np.ndarray], test_rows: pd.DataFrame,
                 result: SearchResult) -> dict[str, pd.DataFrame]:
    """The tables logged with the run: comparison, MAE by step and week, seed check, search trials."""
    scores = {name: score(actual, f) for name, f in forecasts.items()}
    comparison = pd.DataFrame({name: asdict(s) | {"skill": s.skill} for name, s in scores.items()}).T
    return {
        "test_comparison": comparison,
        "test_mae_by_step": mae_by(actual, forecasts, test_rows["step_of_horizon"].to_numpy()),
        "test_mae_by_week": mae_by(actual, forecasts, _week_start(test_rows.index)),
        "seed_check": result.seed_check,
        "search_trials": result.trials_table,
    }


def _run_params(as_of: date, snapshot_day: date, features: pd.DataFrame, periods: Splits, budget_minutes: float,
                result: SearchResult, champion: Champion | None) -> dict:
    """The MLflow parameters of the run."""
    return {
        "as_of": as_of.isoformat(), "snapshot_day": snapshot_day.isoformat(), "features_hash": features_hash(features),
        "features_rows": len(features), "git_commit": git_commit(), "test_month": periods.test.label(),
        "folds": "; ".join(w.label() for w in periods.validation), "budget_minutes": budget_minutes,
        "search_kept": result.kept, "champion_before": champion.version if champion else "none",
    }


def _run_metrics(candidate: Score, champion_score: Score | None, result: SearchResult, decision) -> dict:
    """The MLflow metrics of the run."""
    metrics = {
        "test_mae": candidate.mae, "test_zero_mae": candidate.zero_mae, "test_skill": candidate.skill,
        "test_rows": candidate.rows, "fold_mae": result.cv_mae, "fold_mae_default": result.default_cv_mae,
        "seed_spread": result.seed_spread, "search_trials": result.trials, "search_pruned": result.pruned,
        "search_seconds": result.seconds, "promoted": float(decision.promote),
    }
    if champion_score is not None:
        metrics |= {"champion_test_mae": champion_score.mae, "champion_test_skill": champion_score.skill}
    return metrics


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    """Run the weekly training end to end and return the exit code."""
    args = parse_args(argv)
    as_of = args.as_of or today or datetime.now(timezone.utc).date()
    snapshot_day, features = newest_snapshot(as_of)
    # The test month follows the data, not the calendar: with an older snapshot its last days would be empty.
    periods = splits(snapshot_day)
    validation_span = Window(periods.validation[0].start, periods.validation[-1].end)
    print(f"weekly {as_of}: snapshot {snapshot_day}, test month {periods.test.label()}, "
          f"folds {validation_span.label()}")

    result = search(features, periods.validation, args.budget_minutes * 60)
    print(f"search: {result.trials} trials ({result.pruned} pruned) in {result.seconds:.0f} s; "
          f"kept {result.kept}, fold MAE {result.cv_mae:.2f} MW (default {result.default_cv_mae:.2f})")

    test_rows = scoring_rows(features, periods.test)
    actual = test_rows["target"]
    registry = open_registry(enabled=not args.no_mlflow)
    champion = registry.champion()
    candidate_model, forecasts = _test_forecasts(features, test_rows, periods.test.cutoff, result.settings, champion)
    candidate = score(actual, forecasts["candidate"])
    champion_score = score(actual, forecasts["champion"]) if champion is not None else None
    decision = PromotionPolicy().decide(candidate, champion_score)

    tables = _test_tables(actual, forecasts, test_rows, result)
    params = _run_params(as_of, snapshot_day, features, periods, args.budget_minutes, result, champion)
    metrics = _run_metrics(candidate, champion_score, result, decision)

    version = registry.log_weekly(
        run_name=f"weekly {as_of}", params=params, metrics=metrics, tables=tables, model=candidate_model,
        example=test_rows[FEATURES].head(5), settings=result.settings, promote=decision.promote, reason=decision.reason,
        test_scores={name: float(metrics[name]) for name in TEST_SCORES},
    )
    print(tables["test_comparison"].round(3).to_string())
    print(f"{MODEL_NAME} version {version}: {'promoted to champion' if decision.promote else 'not promoted'} "
          f"({decision.reason}); settings {result.settings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
