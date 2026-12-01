"""Nightly refit and forecast for D+1, after the daily ingest and transform.

    uv run python -m src.training.nightly [--as-of YYYY-MM-DD] [--no-mlflow]

D is the as-of day (UTC). The job:
1. loads the feature snapshot written today (it holds the 96 rows of D+1, without target),
2. reads the champion's settings from the registry (the weekly run chose them),
3. refits them on every measured value up to 22:45 on D, with recency weights,
4. forecasts the 96 quarter-hours of D+1 and stores them with issue time 23:20 on D,
   the champion version and this run's id (ForecastRepository),
5. logs two scores next to the forecast: the champion's weekly score on its test
   month (champion_test_*), and the score of the forecast issued for D-1, now that
   D-1 is measured (yesterday_*; yesterday_rows = 0 while no such forecast exists).
   The second is the signal for MS4 when the champion falls behind the zero forecast.
   Choosing the champion stays with the weekly run.

Without MLflow (--no-mlflow) there is no champion: the default settings are used
and the forecast is stored with model version "default".
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from src.ingestion.db import IngestionRun, ensure_schema, get_conn
from src.ingestion.repository import ForecastRepository
from src.ingestion.transform import HORIZON_STEPS, ISSUE_TIME_UTC

from .evaluation import score_available
from .inputs import features_hash, git_commit, snapshot_on
from .models import DEFAULT_SETTINGS, FEATURES, ModelSettings, fit
from .periods import day_start, train_cutoff
from .registry import MODEL_NAME, Champion, open_registry


class NoChampionError(LookupError):
    """The registry has no champion yet: run src.training.weekly once first."""


class ForecastRowsMissing(ValueError):
    """The feature snapshot lacks rows of the forecast day (transform.py adds them)."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line: optional --as-of day and the --no-mlflow switch."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--as-of", type=date.fromisoformat, default=None, help="day D (UTC), default today")
    p.add_argument("--no-mlflow", action="store_true", help="no registry: default settings, nothing logged")
    return p.parse_args(argv)


def forecast_rows(features: pd.DataFrame, forecast_day: pd.Timestamp) -> pd.DataFrame:
    """Return the 96 feature rows of the forecast day, or raise when some are missing."""
    rows = features[(features.index >= forecast_day) & (features.index < forecast_day + pd.Timedelta(days=1))]
    if len(rows) != HORIZON_STEPS:
        raise ForecastRowsMissing(f"{len(rows)} of {HORIZON_STEPS} rows for {forecast_day:%d.%m.%Y} in the feature snapshot")
    return rows


def _settings_to_refit(champion: Champion | None, mlflow_off: bool, tracking_uri: str) -> tuple[ModelSettings, str]:
    """Pick the settings and version label to refit: the champion's, or the defaults without MLflow."""
    if champion is None and not mlflow_off:
        raise NoChampionError(f"no '{MODEL_NAME}' champion in {tracking_uri}; run src.training.weekly first")
    return (champion.settings, champion.version) if champion else (DEFAULT_SETTINGS, "default")


def _print_summary(as_of: date, rows_loaded: int, forecast_day: pd.Timestamp, issue_time: pd.Timestamp,
                   version: str, forecast: pd.Series, metrics: dict, yesterday: date) -> None:
    """Print the nightly result lines: forecast count, champion test score, yesterday's score."""
    print(f"nightly {as_of}: {rows_loaded} forecasts for {forecast_day:%d.%m.%Y}, issued {issue_time:%d.%m. %H:%M} UTC, "
          f"{MODEL_NAME} version {version}; mean {forecast.mean():.1f} MW")
    if "champion_test_skill" in metrics:
        print(f"champion on its test month: MAE {metrics['champion_test_mae']:.2f} MW, "
              f"skill {metrics['champion_test_skill']:+.1%}")
    if "yesterday_mae" in metrics:
        print(f"forecast for {yesterday}: MAE {metrics['yesterday_mae']:.2f} MW, zero {metrics['yesterday_zero_mae']:.2f}, "
              f"skill {metrics['yesterday_skill']:+.1%} on {metrics['yesterday_rows']} quarter-hours")


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    """Run the nightly refit, store the D+1 forecast and log the scores."""
    args = parse_args(argv)
    as_of = args.as_of or today or datetime.now(timezone.utc).date()
    features = snapshot_on(as_of)

    registry = open_registry(enabled=not args.no_mlflow)
    champion = registry.champion()
    settings, version = _settings_to_refit(champion, args.no_mlflow, registry.tracking_uri)

    forecast_day = day_start(as_of + timedelta(days=1))
    cutoff = train_cutoff(forecast_day)
    rows = forecast_rows(features, forecast_day)
    model = fit(settings, features, cutoff)
    forecast = pd.Series(model.predict(rows[FEATURES]), index=rows.index, name="forecast_mw")
    issue_time = day_start(as_of) + pd.Timedelta(f"{ISSUE_TIME_UTC}:00")

    conn = get_conn()
    try:
        ensure_schema(conn)
        forecasts = ForecastRepository(conn)
        with IngestionRun(conn, "swissgrid_forecast", "nightly", snapshot_date=as_of) as run:
            metrics = {"forecast_mean_mw": float(forecast.mean()), "forecast_std_mw": float(forecast.std()),
                       "yesterday_rows": 0}
            if champion is not None:
                metrics |= {f"champion_{name}": value for name, value in champion.test_scores.items()}
            yesterday = as_of - timedelta(days=1)
            realised = score_available(forecasts.for_target_day(yesterday), features["target"])
            if realised is not None:
                metrics |= {"yesterday_mae": realised.mae, "yesterday_zero_mae": realised.zero_mae,
                            "yesterday_skill": realised.skill, "yesterday_rows": realised.rows}

            run_id = registry.log_nightly(
                run_name=f"nightly {as_of}",
                params={"as_of": as_of.isoformat(), "champion_version": version, "train_cutoff": str(cutoff),
                        "features_hash": features_hash(features), "git_commit": git_commit(), **settings.as_params()},
                metrics=metrics, model=model, example=rows[FEATURES].head(5),
            )
            run.rows_loaded = forecasts.save(issue_time, forecast, MODEL_NAME, version, run_id)
            run.message = f"forecast for {forecast_day:%Y-%m-%d}, {MODEL_NAME} version {version}, run {run_id}"
    finally:
        conn.close()

    _print_summary(as_of, run.rows_loaded, forecast_day, issue_time, version, forecast, metrics, yesterday)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
