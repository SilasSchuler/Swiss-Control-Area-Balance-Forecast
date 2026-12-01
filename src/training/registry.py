"""MLflow adapter: the only training module that talks to the tracking server.

Registry design:
- Each weekly run registers one version of MODEL_NAME: the chosen settings and a
  model fitted up to the test month. Its settings and its scores on the test month
  are version tags, so they survive when the run itself is deleted. Models are stored as LightGBM boosters, in
  LightGBM's own text format, so loading one runs no pickled code. The settings travel as a version tag, so the
  nightly job can refit them without loading the model.
- The alias CHAMPION points to the version the champion rule last promoted.
- Nightly refits are runs in their own experiment that name the champion version;
  they are not registered. Each stored forecast carries that version and its run id.

`open_registry(enabled=False)` gives a registry that logs nothing and has no
champion, for runs without a reachable server (CI before MLflow on Cloud Run).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")   # one line per file in CI logs
# MLflow prints an emoji with each run link; a Windows console (cp1252) cannot encode it
# and the run would end with UnicodeEncodeError after its model was already logged.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")
import mlflow  # noqa: E402
import mlflow.lightgbm  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from src.ingestion.config import SETTINGS  # noqa: E402

from .models import ModelSettings  # noqa: E402

MODEL_NAME = "swissgrid-imbalance"
CHAMPION = "champion"
WEEKLY_EXPERIMENT = "swissgrid-weekly-training"
NIGHTLY_EXPERIMENT = "swissgrid-nightly-refit"


TEST_SCORES = ("test_mae", "test_zero_mae", "test_skill", "test_rows", "fold_mae")


@dataclass(frozen=True)
class Champion:
    """The registered version the champion alias points to, with its settings and weekly scores."""

    version: str
    settings: ModelSettings
    run_id: str
    test_scores: dict[str, float]   # its weekly scores on the test month (TEST_SCORES), empty without the tag


class ModelRegistry:
    """Read and write model versions, tags and runs on one MLflow tracking server."""

    def __init__(self, tracking_uri: str) -> None:
        """Point MLflow at the tracking server."""
        mlflow.set_tracking_uri(tracking_uri)
        self._client = MlflowClient(tracking_uri)
        self.tracking_uri = tracking_uri

    def champion(self) -> Champion | None:
        """Return the version behind the champion alias, or None before the first weekly run."""
        try:
            version = self._client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
        except MlflowException as exc:
            # No registered model yet, or no alias set: the next weekly run is the first run.
            if exc.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
                return None
            raise
        settings = ModelSettings.from_params(json.loads(version.tags["settings"]))
        return Champion(version=version.version, settings=settings, run_id=version.run_id,
                        test_scores=json.loads(version.tags.get("test_scores", "{}")))

    def log_weekly(self, *, run_name: str, params: dict, metrics: dict, tables: dict[str, pd.DataFrame],
                   model, example: pd.DataFrame, settings: ModelSettings, promote: bool, reason: str,
                   test_scores: dict[str, float]) -> str:
        """Log the weekly run, register its model, and move the champion alias if promoted."""
        mlflow.set_experiment(WEEKLY_EXPERIMENT)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({**params, **settings.as_params()})
            mlflow.log_metrics(metrics)
            for name, table in tables.items():
                mlflow.log_text(table.to_csv(), f"{name}.csv")
            info = mlflow.lightgbm.log_model(model.booster_, name="model", registered_model_name=MODEL_NAME,
                                             input_example=example)
        version = str(info.registered_model_version)
        self._client.set_model_version_tag(MODEL_NAME, version, "settings", json.dumps(settings.as_params()))
        self._client.set_model_version_tag(MODEL_NAME, version, "promotion", reason)
        self._client.set_model_version_tag(MODEL_NAME, version, "test_scores", json.dumps(test_scores))
        if promote:
            self._client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
        return version

    def log_nightly(self, *, run_name: str, params: dict, metrics: dict, model, example: pd.DataFrame) -> str:
        """Log the nightly refit as an unregistered run and return its run id."""
        mlflow.set_experiment(NIGHTLY_EXPERIMENT)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.lightgbm.log_model(model.booster_, name="model", input_example=example)
        return run.info.run_id


class NoRegistry:
    """Stands in when MLflow is switched off: no champion, nothing logged."""

    tracking_uri = "off"

    def champion(self) -> None:
        """Return no champion."""
        return None

    def log_weekly(self, **_) -> str:
        """Log nothing and return a placeholder version."""
        return "not registered"

    def log_nightly(self, **_) -> None:
        """Log nothing."""
        return None


def open_registry(enabled: bool) -> ModelRegistry | NoRegistry:
    """Return the MLflow registry, or a no-op registry when MLflow is off."""
    return ModelRegistry(SETTINGS.mlflow_tracking_uri) if enabled else NoRegistry()
