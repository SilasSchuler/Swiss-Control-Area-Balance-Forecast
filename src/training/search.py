"""Bayesian search for the model settings (training_shifting_window.ipynb, section 8).

Seven settings: six of LightGBM and the half-life of the recency weights. Optuna's
TPE sampler proposes the next trial where earlier trials scored well. Each trial
is scored on the five one-month folds before the test month:

- Early stopping: each fold grows up to MAX_TREES trees and stops PATIENCE trees
  after its own best point.
- One tree count for all folds (`mean_curve_min`): the lowest point of the mean
  curve over the folds, as in production. Two earlier versions were optimistic:
  scoring each fold at its own best count (by 1.4 MW), and holding a stopped
  fold at its last value (by about 1 MW), so only counts every fold reached count.
- Drop bad trials: MedianPruner after each fold.
- Time budget instead of a trial count, in two stages: stage 1 broad, starting
  from the default settings; stage 2 within the range of the 10 best trials.
- Seed check: the three best settings and the default are refitted with three
  other seeds. The search's choice only replaces the default if it wins by more
  than the largest spread between seeds.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .evaluation import score
from .models import DEFAULT_SETTINGS, FEATURES, SEED, ModelSettings, fit
from .periods import Window, folds, training_rows, window_rows
from .weights import recency_weight

warnings.filterwarnings("ignore", message="IProgress not found")   # tqdm, imported by optuna
import optuna  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)

MAX_TREES, PATIENCE = 2000, 100
STAGE1_SHARE = 2 / 3
TOP_N = 10
CHECK_SEEDS = (1, 2, 3)

# name: (low, high, log scale, integer)
SPACE: dict[str, tuple[float, float, bool, bool]] = {
    "learning_rate": (0.01, 0.3, True, False),
    "num_leaves": (4, 128, True, True),
    "min_child_samples": (20, 2000, True, True),
    "subsample": (0.5, 1.0, False, False),
    "colsample_bytree": (0.5, 1.0, False, False),
    "reg_lambda": (1e-3, 100.0, True, False),
    "half_life_days": (7.0, 3650.0, True, False),
}
# DEFAULT_SETTINGS inside the search space: L2 0.001 is as good as none, a half-life
# of 3,650 days as good as no weighting.
DEFAULT_TRIAL = {
    "learning_rate": DEFAULT_SETTINGS.learning_rate, "num_leaves": DEFAULT_SETTINGS.num_leaves,
    "min_child_samples": DEFAULT_SETTINGS.min_child_samples, "subsample": DEFAULT_SETTINGS.subsample,
    "colsample_bytree": DEFAULT_SETTINGS.colsample_bytree, "reg_lambda": 1e-3, "half_life_days": 3650.0,
}


@dataclass(frozen=True, eq=False)
class Fold:
    window: Window
    train: pd.DataFrame
    val: pd.DataFrame


@dataclass(frozen=True, eq=False)
class SearchResult:
    settings: ModelSettings       # the settings to use: tuned, or the default if tuning did not beat it
    kept: str                     # "tuned" or "default"
    cv_mae: float                 # mean fold MAE of `settings` over CHECK_SEEDS, at its tree count
    default_cv_mae: float
    seed_spread: float            # largest standard deviation over seeds among the checked settings
    trials: int
    complete: int
    pruned: int
    seconds: float
    seed_check: pd.DataFrame
    trials_table: pd.DataFrame


def mean_curve_min(curves: list[list[float]]) -> tuple[float, int]:
    """Lowest point of the mean validation curve over the folds, and its tree count.
    Only counts every fold reached: a fold that stopped early has no value beyond it."""
    reached = min(len(c) for c in curves)
    mean = np.mean([c[:reached] for c in curves], axis=0)
    best = int(np.argmin(mean))
    return float(mean[best]), best + 1


def prepare_folds(features: pd.DataFrame, holdout: Window) -> list[Fold]:
    return [Fold(w, training_rows(features, w.cutoff), window_rows(features, w)) for w in folds(holdout)]


def _split(params: dict) -> tuple[dict, float | None]:
    params = dict(params)
    half_life = params.pop("half_life_days", None)
    return params, half_life


def cv_score(params: dict, fold_data: list[Fold], trial: optuna.Trial | None = None, seed: int = SEED) -> tuple[float, int]:
    lgbm, half_life = _split(params)
    curves = []
    for k, fold in enumerate(fold_data):
        model = lgb.LGBMRegressor(n_estimators=MAX_TREES, objective="l1", subsample_freq=1, verbose=-1,
                                  random_state=seed, **lgbm)
        model.fit(
            fold.train[FEATURES], fold.train["target"],
            sample_weight=recency_weight(fold.train.index, fold.window.cutoff, half_life),
            eval_X=(fold.val[FEATURES],), eval_y=(fold.val["target"],), eval_names=["validation"],
            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        )
        curves.append(model.evals_result_["validation"]["l1"])
        if trial is not None:
            trial.report(sum(min(c) for c in curves) / len(curves), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return mean_curve_min(curves)


def _suggest(trial: optuna.Trial, space: dict) -> dict:
    return {
        name: (trial.suggest_int if is_int else trial.suggest_float)(name, low, high, log=log)
        for name, (low, high, log, is_int) in space.items()
    }


def _objective(fold_data: list[Fold], space: dict):
    def objective(trial: optuna.Trial) -> float:
        mae, trees = cv_score(_suggest(trial, space), fold_data, trial)
        trial.set_user_attr("trees", trees)
        return mae
    return objective


def _run_stage(space: dict, budget_s: float, fold_data: list[Fold], start_with: dict, seed: int) -> optuna.Study:
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    study.enqueue_trial(start_with)   # a known good point first: the stage cannot end worse than it
    study.optimize(_objective(fold_data, space), timeout=budget_s)
    return study


def _complete(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]


def narrowed(trials: list[optuna.trial.FrozenTrial], space: dict, top: int = TOP_N) -> dict:
    """Each range shrunk to what the best `top` trials used, on the same scale."""
    best = sorted(trials, key=lambda t: t.value)[:top]
    out = {}
    for name, (low, high, log, is_int) in space.items():
        values = [t.params[name] for t in best]
        lo, hi = min(values), max(values)
        if lo == hi:
            lo, hi = max(low, lo * 0.9), min(high, hi * 1.1)
        if is_int:
            lo, hi = int(lo), max(int(round(hi)), int(lo) + 1)
        out[name] = (lo, hi, log, is_int)
    return out


def _settings(params: dict, trees: int) -> ModelSettings:
    return ModelSettings(**params, n_estimators=trees)


def _fold_mae(settings: ModelSettings, fold_data: list[Fold], seed: int) -> float:
    maes = []
    for fold in fold_data:
        model = fit(settings, fold.train, fold.window.cutoff, seed)
        maes.append(score(fold.val["target"], model.predict(fold.val[FEATURES])).mae)
    return float(np.mean(maes))


def _trials_table(stages: list[optuna.Study]) -> pd.DataFrame:
    rows = []
    for stage, study in enumerate(stages, start=1):
        for t in study.trials:
            rows.append({"stage": stage, "trial": t.number, "state": t.state.name.lower(), "mae": t.value,
                         "trees": t.user_attrs.get("trees"), "folds_run": len(t.intermediate_values), **t.params})
    return pd.DataFrame(rows)


def search(features: pd.DataFrame, holdout: Window, budget_s: float, seed: int = SEED) -> SearchResult:
    t0 = time.perf_counter()
    fold_data = prepare_folds(features, holdout)
    stage1 = _run_stage(SPACE, budget_s * STAGE1_SHARE, fold_data, DEFAULT_TRIAL, seed)
    stage2 = _run_stage(narrowed(_complete(stage1), SPACE), budget_s * (1 - STAGE1_SHARE), fold_data,
                        stage1.best_params, seed)
    stages = [stage1, stage2]

    default_trial = stage1.trials[0]   # the enqueued default; never pruned (pruning starts at trial 6)
    candidates: dict[str, ModelSettings] = {"default": _settings(DEFAULT_TRIAL, default_trial.user_attrs["trees"])}
    seen = {tuple(round(v, 6) for v in DEFAULT_TRIAL.values())}
    for t in sorted((t for s in stages for t in _complete(s)), key=lambda t: t.value):
        key = tuple(round(v, 6) for v in t.params.values())
        if key in seen:
            continue
        seen.add(key)
        candidates[f"tuned #{len(candidates)}"] = _settings(t.params, t.user_attrs["trees"])
        if len(candidates) == 4:
            break

    seed_rows = []
    for name, settings in candidates.items():
        per_seed = [_fold_mae(settings, fold_data, s) for s in CHECK_SEEDS]
        seed_rows.append({"setting": name, "trees": settings.n_estimators, "mean": float(np.mean(per_seed)),
                          "spread": float(np.std(per_seed, ddof=1)), **{f"seed {s}": v for s, v in zip(CHECK_SEEDS, per_seed)}})
    seed_check = pd.DataFrame(seed_rows).set_index("setting")

    tuned = seed_check.drop("default")
    best_tuned = tuned["mean"].idxmin() if len(tuned) else None
    spread = float(seed_check["spread"].max())
    gap = seed_check.loc["default", "mean"] - seed_check.loc[best_tuned, "mean"] if best_tuned else 0.0
    kept = best_tuned if best_tuned and gap > spread else "default"

    trials = _trials_table(stages)
    return SearchResult(
        settings=candidates[kept],
        kept="default" if kept == "default" else "tuned",
        cv_mae=float(seed_check.loc[kept, "mean"]),
        default_cv_mae=float(seed_check.loc["default", "mean"]),
        seed_spread=spread,
        trials=len(trials),
        complete=int((trials["state"] == "complete").sum()),
        pruned=int((trials["state"] == "pruned").sum()),
        seconds=time.perf_counter() - t0,
        seed_check=seed_check,
        trials_table=trials,
    )
