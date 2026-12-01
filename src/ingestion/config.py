"""Environment-driven configuration.

Works in both run modes:
- host (`uv run ...`): loads .env from the repo root, services reached via
  the localhost port mappings (127.0.0.1:5432 / 127.0.0.1:9000); with
  ENV_FILE=.env.cloud the cloud services instead (README, "Run against the cloud").
- container (`docker compose --profile pipeline run --rm pipeline ...`):
  compose injects the env vars; services reached via the docker network names.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
SWGR_DATA_DIR = DATA_DIR / "SWGR"

# ENV_FILE picks the settings file: .env (local Docker services, the default) or .env.cloud
# (GCS, Cloud SQL, MLflow on Cloud Run; see .env.cloud.example). A named file that is missing
# stops the run, so a cloud run never falls back to the local defaults. Variables already set in
# the shell win over the file.
ENV_FILE = REPO_ROOT / os.getenv("ENV_FILE", ".env")
if "ENV_FILE" in os.environ and not ENV_FILE.is_file():
    raise FileNotFoundError(f"ENV_FILE={os.environ['ENV_FILE']} does not exist in {REPO_ROOT}")
load_dotenv(ENV_FILE)

RAW_BUCKET = "raw"
FEATURES_BUCKET = "features"

@dataclass(frozen=True)
class Settings:
    postgres_host: str = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    postgres_db: str = os.getenv("POSTGRES_DB", "SWGR")
    postgres_user: str = os.getenv("POSTGRES_USER", "sharedUser")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "")

    minio_endpoint: str = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
    minio_admin: str = os.getenv("MINIO_ADMIN", "minioadmin")
    minio_secret: str = os.getenv("MINIO_SECRET", "")
    storage_backend: str = os.getenv("STORAGE_BACKEND", "minio")  # minio | gcs
    gcs_bucket: str = os.getenv("GCS_BUCKET", "")
    swgr_url_raw: str = os.getenv("SWGR_URL_RAW", "https://www.swissgrid.ch/en/home/customers/topics/energy-data-ch.html")
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")


SETTINGS = Settings()