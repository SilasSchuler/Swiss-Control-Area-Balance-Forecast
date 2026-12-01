"""Weekly training: search the settings, test them on the last month, register the
model and apply the champion rule.

    uv run python -m src.training.weekly [--as-of YYYY-MM-DD] [--budget-minutes 20] [--no-mlflow]

1. Load the newest feature snapshot up to the as-of day (the feature store).
2. Test month = the last whole month before the snapshot day; folds = the five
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
from datetime import date, datetime, timezone

import pandas as pd

from .evaluation import mae_by, score
from .inputs import features_hash, git_commit, load_snapshot
from .models import FEATURES, fit
from .periods import folds, holdout_window, window_rows
from .promotion import PromotionPolicy
from .registry import MODEL_NAME, TEST_SCORES, open_registry
from .search import search

DEFAULT_BUDGET_MINUTES = 20   # runs once a week, so it can spend more than the nightly job


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--as-of", type=date.fromisoformat, default=None, help="run date (UTC), default today")
    p.add_argument("--budget-minutes", type=float, default=DEFAULT_BUDGET_MINUTES, help="time budget of the search")
    p.add_argument("--no-mlflow", action="store_true", help="log and register nothing (no tracking server needed)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    args = parse_args(argv)
    as_of = args.as_of or today or datetime.now(timezone.utc).date()
    snapshot_day, features = load_snapshot(as_of, exact=False)
    # The test month follows the data, not the calendar: with an older snapshot its last days would be empty.
    holdout = holdout_window(snapshot_day)
    fold_windows = folds(holdout)
    print(f"weekly {as_of}: snapshot {snapshot_day}, test month {holdout.label()}, "
          f"folds {fold_windows[0].label().split(' to ')[0]} to {fold_windows[-1].label().split(' to ')[1]}")

    result = search(features, holdout, args.budget_minutes * 60)
    print(f"search: {result.trials} trials ({result.pruned} pruned) in {result.seconds:.0f} s; "
          f"kept {result.kept}, fold MAE {result.cv_mae:.2f} MW (default {result.default_cv_mae:.2f})")

    test = window_rows(features, holdout)
    actual = test["target"]
    candidate_model = fit(result.settings, features, holdout.cutoff)
    candidate_forecast = candidate_model.predict(test[FEATURES])
    candidate = score(actual, candidate_forecast)

    registry = open_registry(enabled=not args.no_mlflow)
    champion = registry.champion()
    forecasts = {"candidate": candidate_forecast}
    champion_score = None
    if champion is not None:
        champion_forecast = fit(champion.settings, features, holdout.cutoff).predict(test[FEATURES])
        champion_score = score(actual, champion_forecast)
        forecasts["champion"] = champion_forecast
    forecasts |= {"lag192": test["imbalance_lag192"].to_numpy(), "lag672": test["imbalance_lag672"].to_numpy()}
    decision = PromotionPolicy().decide(candidate, champion_score)

    week = (test.index.normalize() - pd.to_timedelta(test.index.dayofweek, unit="D")).strftime("%Y-%m-%d")
    comparison = pd.DataFrame({name: vars(score(actual, f)) for name, f in forecasts.items()}).T
    comparison["skill"] = 1 - comparison["mae"] / comparison["zero_mae"]
    tables = {
        "test_comparison": comparison,
        "test_mae_by_step": mae_by(actual, forecasts, test["step_of_horizon"].to_numpy()),
        "test_mae_by_week": mae_by(actual, forecasts, week),
        "seed_check": result.seed_check,
        "search_trials": result.trials_table,
    }
    params = {
        "as_of": as_of.isoformat(), "snapshot_day": snapshot_day.isoformat(), "features_hash": features_hash(features),
        "features_rows": len(features), "git_commit": git_commit(), "test_month": holdout.label(),
        "folds": "; ".join(w.label() for w in fold_windows), "budget_minutes": args.budget_minutes,
        "search_kept": result.kept, "champion_before": champion.version if champion else "none",
    }
    metrics = {
        "test_mae": candidate.mae, "test_zero_mae": candidate.zero_mae, "test_skill": candidate.skill,
        "test_rows": candidate.rows, "fold_mae": result.cv_mae, "fold_mae_default": result.default_cv_mae,
        "seed_spread": result.seed_spread, "search_trials": result.trials, "search_pruned": result.pruned,
        "search_seconds": result.seconds, "promoted": float(decision.promote),
    }
    if champion_score is not None:
        metrics |= {"champion_test_mae": champion_score.mae, "champion_test_skill": champion_score.skill}

    version = registry.log_weekly(
        run_name=f"weekly {as_of}", params=params, metrics=metrics, tables=tables, model=candidate_model,
        example=test[FEATURES].head(5), settings=result.settings, promote=decision.promote, reason=decision.reason,
        test_scores={name: float(metrics[name]) for name in TEST_SCORES},
    )
    print(comparison.round(3).to_string())
    print(f"{MODEL_NAME} version {version}: {'promoted to champion' if decision.promote else 'not promoted'} "
          f"({decision.reason}); settings {result.settings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
