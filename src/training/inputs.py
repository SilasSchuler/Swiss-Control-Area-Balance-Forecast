"""What a training run reads, and how to name it for reproducibility: the feature
snapshot (through the feature store), a content hash of it, and the git commit."""

from __future__ import annotations

import hashlib
import os
import subprocess
from datetime import date

import pandas as pd

from src.ingestion.config import REPO_ROOT
from src.ingestion.repository import FeatureSnapshotRepository
from src.ingestion.storage import get_client
from src.ingestion.transform import FEATURE_COLUMNS


class NoFeatureSnapshot(LookupError):
    """The feature store holds no snapshot for the day a run needs."""


def load_snapshot(as_of: date, exact: bool) -> tuple[date, pd.DataFrame]:
    """The feature table stored on `as_of`, or with exact=False the newest one up to it."""
    repo = FeatureSnapshotRepository(get_client())
    stored = [d for d in repo.dates() if d <= as_of]
    if exact and as_of not in stored:
        raise NoFeatureSnapshot(f"no feature snapshot for {as_of}; run src.ingestion.transform first")
    if not stored:
        raise NoFeatureSnapshot(f"no feature snapshot up to {as_of}")
    day = as_of if exact else stored[-1]
    features = repo.load(day)
    require_feature_columns(day, features)
    return day, features


class OutdatedFeatureSnapshot(LookupError):
    """The snapshot was written by an older transform and lacks columns the model needs."""


def require_feature_columns(day: date, features: pd.DataFrame) -> None:
    """Raise if `features` lacks a column of the current FEATURE_COLUMNS or the target."""
    missing = [c for c in ("target", *FEATURE_COLUMNS) if c not in features.columns]
    if missing:
        raise OutdatedFeatureSnapshot(
            f"feature snapshot {day} lacks {missing}: it was written by an older "
            "src.ingestion.transform; run the transform again to write a current snapshot")


def features_hash(features: pd.DataFrame) -> str:
    """Content hash of the table: equal tables give equal hashes, whatever file they came from."""
    return hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest()[:16]


def git_commit() -> str:
    if sha := os.getenv("GITHUB_SHA"):
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
