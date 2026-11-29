# Swiss-Control-Area-Balance-Forecast
HSLU H26 Machine Learning Operations Project.

The task is to build a complete data ingestion pipeline to train a machine learning model. Everything has to be built to withstand a productive system on the cloud.

| | |
|---|---|
| **Milestone** | MS3, training pipeline (due 03.12.2026) |
| **Proposal** | [docs/proposal_m1.pdf](docs/proposal_m1.pdf), [docs/proposal_m2.pdf](docs/proposal_m2.pdf) |
| **MS2 summary & review response** | [docs/ms2_summary.pdf](docs/ms2_summary.pdf) |
| **Feature store** | Dated Parquet in the GCS bucket, `features/control-area-features/date=YYYY-MM-DD/features.parquet` (see [Data flow](#data-flow)) |
| **Pipeline runs** | [GitHub Actions](https://github.com/SilasSchuler/Swiss-Control-Area-Balance-Forecast/actions) |


## Use Case

A modern problem of electric grids is no longer the production, which has countless options
to be sustained, but rather system imbalance. Internal photovoltaic energy production spikes during
the day and needs to be sustained at night and during winter. On the external side, neighbouring
countries have their own energy overflow, which needs to be contained within an acceptable range to
maintain net stability. Energy companies have their internal observations, but normal people do not
have a way to predict net stability.


Prediction: Swiss control area imbalance (Total System Imbalance, MW)

Issue time: every night at T = 23:20 UTC on day D, one forecast for all 96
quarter-hours of D+1 (non-recursive). Only values published before T are used.

Success criterion: MAE = (1/N) * sum(|y_hat_t - y_t|) over 15-min steps.
Live MAE is scored against first-published values (the daily snapshot). A second figure against corrected values follows after the six-month revision window.

Baseline: persistence with a lag that exists at issue time. A lag of one day
(t-96) is not available for the last steps of D+1, so the baselines are
t-192 (96.09 MW) and t-672 (94.26 MW), see "Calculate Baseline".
The 103.105 MW from the proposal used an unavailable lag and is superseded.

Target: MAE below 80.1 MW, which is 15 percent better than the best baseline
(t-672, 94.26 MW).


## What is known when

Issue time T = 23:20 UTC on day D. The last value known at T is about 22:45 UTC
on D, so the last step of D+1 (23:45) is 100 quarter-hours later. A lag used for
every step must be at least 100 steps (`MIN_LAG` in `src/ingestion/transform.py`).
Shorter windows are allowed only where `build_features` sets them to NaN for the
steps they would leak into.

| Input | Published | Time zone | Used at T |
|---|---|---|---|
| Total System Imbalance (label) | Daily file, every 15 min, lag at most 10 min | UTC (yearly 2024 and 2025 files: Zurich local time, converted) | Lags 192 and 672; lag 96 only for steps up to 22:45 (NaN for 23:00 to 23:45 of D+1); mean, max and last value of D up to 22:45; mean of the same quarter-hour on D-1 to D-7 |
| AE-Preis | Same row as the label, so it would leak the label if unlagged | same | Only as lags 192 and 672 |
| Calendar features | Known in advance | Zurich local time (step of horizon: UTC) | Yes |

Daily file: rolling window of about 24 hours (99 rows on 25.10.2026).
Yearly files: corrected values, used for backfill. In the transform they win
over daily snapshots. Swissgrid revises values for up to six months.
Not used: lags t-1 to t-4 and all other short lags.


## Data

- **Swissgrid Energy Balance Data:** Dataset of control area balance, activated secondary energies and tertiary energies, and international cooperation IGCC. All leading to total system imbalance and the balancing energy price. All values are quarter hourly.
  - **Source:** [Swissgrid Energy Data](https://www.swissgrid.ch/en/home/customers/topics/energy-data-ch.html)

- **Volume:** 69,463 quarter-hours since 01.11.2024 (Zurich time), growing by 96 rows per day.
- **Access:** the pipeline reads the download links from the Swissgrid energy data page, so a changed file URL does not break it. Terms of use: Non-binding data offer not falling under copyright. Since information is intended for general information purposes only, there is no guarantee as to the correctness or accessibility. 
- **Fallback:** ENTSO-E imbalance data (not implemented yet).

## Architecture

![Architecture M2](attachments/Architecture_M2.png)

| Component | Status |
|---|---|
| Ingestion (daily + backfill), raw snapshots in GCS, rows in Cloud SQL | Done in MS2, moved to GCP in MS3, see [`src/ingestion/energy_balance.py`](src/ingestion/energy_balance.py) |
| Content check, retries, quarantine of rejected downloads | Done in MS3, see [`src/ingestion/checks.py`](src/ingestion/checks.py) |
| Features and feature store (dated Parquet in GCS) | Done, see [`src/ingestion/transform.py`](src/ingestion/transform.py) and [`src/ingestion/repository.py`](src/ingestion/repository.py) |
| Rebuild from storage and restore check | Done in MS3, see [`src/ingestion/restore_check.py`](src/ingestion/restore_check.py) |
| Training pipeline, MLflow tracking and registry (Cloud Run) | In progress for MS3 |
| Inference pipeline and UI | Planned for MS4, placeholder in [`ui/`](ui/README.md) |

# Setup

## Quick start

```
git clone https://github.com/SilasSchuler/Swiss-Control-Area-Balance-Forecast.git
cd Swiss-Control-Area-Balance-Forecast
cp .env.example .env              # fill in the passwords
uv sync --locked                  # pinned dependencies from uv.lock
docker compose up -d              # Postgres, MinIO, MLflow, pgAdmin

uv run python -m src.ingestion.energy_balance all
uv run python -m src.ingestion.transform
uv run python -m pytest tests -q
```

## UV Environment

UV is generous on both Windows and Mac devices, which makes it more generous for a group project.

```
# On every update. --locked fails instead of changing uv.lock.
uv sync --locked

# Add a new library to the project.
uv add {library}

# Add a library that only notebooks or tests need (dev group, not in the Docker image).
uv add --dev {library}

# Run python scripts
uv run {script}
```

## Configuration

`src/ingestion/config.py` reads these from the environment, or from `.env` in the repo root.
`.env` is gitignored.

| Variable | Default | Purpose |
|---|---|---|
| `STORAGE_BACKEND` | `minio` | `minio` locally, `gcs` in CI |
| `GCS_BUCKET` | | bucket name, needed with `gcs` |
| `MINIO_ENDPOINT` | `http://localhost:9000` | local object storage |
| `MINIO_ADMIN`, `MINIO_SECRET` | `minioadmin`, empty | MinIO login, also used by compose |
| `POSTGRES_HOST`, `POSTGRES_PORT` | `localhost`, `5432` | Postgres, or the Cloud SQL Auth Proxy in CI |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | `SWGR`, `sharedUser`, empty | database login |
| `SWGR_URL_RAW` | the Swissgrid energy data page | page the download links are read from |
| `PGADMIN_DEFAULT_EMAIL`, `PGADMIN_DEFAULT_PASSWORD`, `PGADMIN_PORT` | `PGADMIN_PORT=8085` | compose only |

To run against GCS from your own machine, log in once with
`gcloud auth application-default login` and set `STORAGE_BACKEND=gcs` and `GCS_BUCKET`.

## Docker Containers

Build docker containers
```
docker compose up -d

# When finished
docker compose down
```

Run the pipeline in its own container (root `dockerfile`, dependencies from `uv.lock`)
```
docker compose --profile pipeline run --rm pipeline src.ingestion.energy_balance all
docker compose --profile pipeline run --rm pipeline src.ingestion.transform

# Unit tests inside the image
docker build --target test .
```
`.github/workflows/docker_build.yml` builds both images on every pull request to `main`.

## Calculate Baseline

```
uv run python -m src.ingestion.baseline

```


Baseline result: persistence MAE on 11,187 test rows (01.07.2026 onward):
Recalculated for MS2, due to issues with the MAE Assumption in proposal.

| Baseline	| MAE (MW) |
|---|---|
| t-192 (same quarter-hour 2 days ago) |	96.09 |
| t-672 (same quarter-hour 7 days ago) |	94.26 |


## Ingestion

```
uv run python -m src.ingestion.energy_balance daily       # today's energy balance
uv run python -m src.ingestion.energy_balance backfill    # all history from Swissgrid Energy Balance
uv run python -m src.ingestion.energy_balance all         # both, daily first (the nightly job)
uv run python -m src.ingestion.energy_balance rebuild     # no download: reload Postgres from the stored raw snapshots
```

Every download is checked before it is stored. A file with no rows, without a timestamp or
imbalance column, a daily file with less than half the rows of the previous one, or a yearly
file that shrank goes to `raw/quarantine/` and is not loaded. A file with the same SHA-256 as
the previous snapshot is not stored again. The result of each file goes to `raw.ingestion_log`.

## Data flow

| Layer | Location | Content |
|---|---|---|
| Raw files | Object storage `raw/control-area-balance/date=YYYY-MM-DD/<source_key>.csv` | Untouched downloads, one dated copy per run (`<source_key>` = `daily-YYYY-MM-DD`, `2024`, `2025`, `2026`) |
| Rejected files | Object storage `raw/quarantine/control-area-balance/date=YYYY-MM-DD/<source_key>.csv` | Downloads that failed the content check, kept for inspection, never loaded |
| Raw rows | Postgres `raw.control_area_balance` | One JSONB row per CSV row, daily snapshots keyed `daily-YYYY-MM-DD` |
| Run log | Postgres `raw.ingestion_log` | One row per file and run: status, rows, SHA-256, message |
| Clean | Postgres `clean.control_area_balance` | Unified columns, UTC, gap-free 15-min grid |
| Features | Postgres `features.control_area_features` | Target, lags, day-D aggregates, calendar features |
| Feature store | Object storage `features/control-area-features/date=YYYY-MM-DD/features.parquet` | The full feature table of each run, read by training by date |

Object storage is MinIO locally (buckets `raw` and `features`) and one GCS bucket in CI, where
`raw/` and `features/` are prefixes. [`src/ingestion/repository.py`](src/ingestion/repository.py)
is the only module that knows these keys.

## Transformation

```
uv run python -m src.ingestion.transform
uv run python -m src.ingestion.transform --no-export     # tables only, no feature Parquet
```

## Restore check

Proves that the stored snapshots alone recreate the database. Run it against an empty Postgres:

```
uv run python -m src.ingestion.energy_balance rebuild
uv run python -m src.ingestion.transform --no-export
uv run python -m src.ingestion.restore_check
```

It exits 1 if the oldest stored daily snapshot is not fully in Postgres or the rebuilt features
differ from the newest stored feature table.

## Schedule and CI

| Workflow | Trigger | What it does |
|---|---|---|
| [`daily_ingest_batch.yml`](.github/workflows/daily_ingest_batch.yml) | every night at 23:07 by cron-job.org, or manually | Unit tests, then `energy_balance all` and `transform` against GCS and Cloud SQL, then checks that the features reach the last 3 hours |
| [`restore_check.yml`](.github/workflows/restore_check.yml) | pull request to `main`, or manually | Empty Postgres on the runner, rebuild from GCS, restore check. Only reads from GCS |
| [`docker_build.yml`](.github/workflows/docker_build.yml) | pull request to `main`, or manually | Builds the pipeline and MLflow images, runs the unit tests inside the image, starts every entry point |

The nightly job and the restore check share the concurrency group `swgr-pipeline`, so a rebuild
never reads a half-written nightly run.

**How the nightly run is started.** GitHub's own `schedule` trigger runs late or skips runs, so
[cron-job.org](https://cron-job.org) calls the
[workflow dispatch API](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event)
every night:

```
POST https://api.github.com/repos/SilasSchuler/Swiss-Control-Area-Balance-Forecast/actions/workflows/daily_ingest_batch.yml/dispatches
Authorization: Bearer <fine-grained token with Actions: write on this repository>
Body: {"ref": "main"}
```

**Login to GCP.** The workflows sign in through
[Workload Identity Federation](https://github.com/google-github-actions/auth), so no
service-account key is stored in GitHub. Cloud SQL is reached through the
[Cloud SQL Auth Proxy](https://cloud.google.com/sql/docs/postgres/sql-proxy) on `127.0.0.1:5432`.

| GitHub setting | Kind | Used for |
|---|---|---|
| `GCP_WIF_PROVIDER` | variable | Workload Identity provider |
| `GCP_SA_EMAIL` | variable | service account the workflows act as |
| `GCS_BUCKET` | variable | bucket for raw snapshots and the feature store |
| `CLOUDSQL_INSTANCE` | variable | Cloud SQL connection name for the proxy |
| `POSTGRES_PASSWORD` | secret | Cloud SQL password of `sharedUser` |

### Servers
| Server | url |
|---|---|
| PostgresSQL | `localhost:5432` from your machine, `postgres:5432` from other containers |
| PGAdmin | http://localhost:8085 |
| Minio Objectstore | http://localhost:9000 (S3 API) |
| MLFlow | http://localhost:5001 |
| development | VS Code, servers are accessible. With above links. |

### Login PGAdmin

Server needs to be loaded manually, if interaction with PostgresSQL DB is required.

| Connection | Address used |
|---|---|
| Your laptop's browser → pgAdmin | `http://localhost:8085` | 
| pgAdmin container → PostgreSQL container | Host `postgres`, port `5432`, user `sharedUser`, password `in .env` | 

# Tests

Run Unit tests to check if transformation of file data happens correctly.

```
uv run python -m pytest tests -q
```

The tests need no database, network or cloud access. They also run in every CI workflow and
inside the Docker `test` stage.

- [`tests/test_transform.py`](tests/test_transform.py) checks the UTC grid and both DST days on
  real Swissgrid data, that the yearly file wins over daily snapshots, that lags take the value
  from exactly that many steps earlier, and that injected errors (empty cells, `n/a`, deleted
  rows, a duplicate, a row without timestamp) become NaN at exactly their quarter-hour. Two
  issue-time tests check every feature column: no value may come from after 22:45 on D, and
  changing values after 22:45 must not change any feature of D+1.
- [`tests/data/`](tests/data/README.md) holds two-week slices of the real 2025 file around
  each DST change and an error copy of the autumn slice. Its README lists every injected error
  and the expected result. Regenerate the files with `uv run python tests/data/make_test_files.py`.

# Repository layout

```
src/ingestion/
  config.py           settings from the environment
  storage.py          object storage adapters (MinIO, GCS)
  repository.py       object keys and table names, raw and feature snapshots
  energy_balance.py   download, check and load the Swissgrid files; rebuild mode
  checks.py           content check and SHA-256 per download (pure)
  db.py               Postgres connection, run log
  transform.py        clean grid and features, feature Parquet export
  baseline.py         persistence baselines
  restore_check.py    compares a rebuild with the stored snapshots
tests/                unit tests and test data
containers/           MLflow image, Postgres init script
notebooks/            exploration (download, baseline)
ui/                   placeholder for the M4 UI
docs/                 proposals and milestone summaries
.github/workflows/    nightly pipeline, restore check, Docker build
Dockerfile            pipeline image: multi-stage, uv, non-root
docker-compose.yml    local Postgres, MinIO, MLflow, pgAdmin
pyproject.toml + uv.lock
.env.example
```

# Useful links

- [Swissgrid energy data](https://www.swissgrid.ch/en/home/customers/topics/energy-data-ch.html): the data source and its terms of use
- [uv documentation](https://docs.astral.sh/uv/): `uv sync`, `uv add`, lock files
- [google-github-actions/auth](https://github.com/google-github-actions/auth): Workload Identity Federation from GitHub Actions
- [Cloud SQL Auth Proxy](https://cloud.google.com/sql/docs/postgres/sql-proxy): how CI reaches Cloud SQL
- [cron-job.org](https://cron-job.org): starts the nightly run
- [GitHub workflow dispatch API](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event): the call cron-job.org makes


# Milestones

## M1 Proposal

Due: 01.10.2026

All docs are in the docs. Folder.


## M2 Feature Pipeline

Due: 05.11.2026

**Deliverable** — working feature pipeline:
1.  Automated data ingestion from a live source (+backfill)
2.  Feature engineering & storage (feature store or versioned Parquet/GCS)
3. Scheduled execution (GitHub Actions / Airflow) — not manual
4. Docker image, pinned deps, informative README

*ALSO IN THE REPO*
– Summary of what you have achieved in this milestone
– Response to MS1 reviewer comments

**Working Summary** (Updated as tasks are completed)
1. Environment Setup
2. Docker Compose for the development environment. 
    - PostgreSQL (Cloud SQL later, for feature table)
    - PGAdmin (Development connection to PostgreSQL)
    - Local Minio Storage (GCS later)
    - MLFlow local, but not yet used.
3. Ingestion Scripts 
4. Feature Engineering
5. Cloud Setup - (moved to M3)
6. Scheduled Execution (GitHub actions)
7. ReadMe, MS1 Response


## M3 Training Pipeline

Due: 03.12.2026

## M4 Live system

Due: 10.01.2027
