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

Success criterion: MAE = (1/N) * sum(|y_hat_t - y_t|) over 15-min steps. The MAE chooses
every model. Skill against the zero forecast, 1 - MAE / zero-forecast MAE on the same rows, is
reported next to it, because it stays comparable across seasons.
Live MAE is scored against first-published values (the daily snapshot). A second figure against corrected values follows after the six-month revision window.

Baselines: persistence with a lag that exists at issue time, t-192 and t-672 (a lag of one day,
t-96, is not available for the last steps of D+1), and the zero forecast (0 MW for every
quarter-hour). See "Calculate Baseline". The 103.105 MW from the proposal used an unavailable
lag and is superseded.

Target: the MS2 target (MAE below 80.1 MW, 15 percent below persistence) is already met by
forecasting 0 MW, so it is replaced by the champion rule: a new model must beat the current
champion's MAE and the zero forecast by at least 1 % skill. The 1 % is observed in MS3 and
fixed in MS4.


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
| Training pipeline: weekly search and registration, nightly refit and forecast | Done in MS3, see [`src/training/`](src/training/) and [Training](#training) |
| MLflow tracking and registry | Local (compose) and on Cloud Run (private), see [`terraform/mlflow.tf`](terraform/mlflow.tf) |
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

uv run python -m src.training.weekly       # search, test and register a model (about 25 minutes)
uv run python -m src.training.nightly      # refit the champion, forecast tomorrow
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

`src/ingestion/config.py` reads these from the environment, or from a settings file in the repo
root: `.env` for the local Docker services (template [`.env.example`](.env.example)), or the file
named by `ENV_FILE`, e.g. `.env.cloud` for GCS, Cloud SQL and MLflow on Cloud Run (template
[`.env.cloud.example`](.env.cloud.example)). Both files are gitignored. Variables set in the shell
win over the file.

| Variable | Default | Purpose |
|---|---|---|
| `STORAGE_BACKEND` | `minio` | `minio` locally, `gcs` in CI |
| `GCS_BUCKET` | | bucket name, needed with `gcs` |
| `MINIO_ENDPOINT` | `http://localhost:9000` | local object storage |
| `MINIO_ADMIN`, `MINIO_SECRET` | `minioadmin`, empty | MinIO login, also used by compose |
| `POSTGRES_HOST`, `POSTGRES_PORT` | `localhost`, `5432` | Postgres, or the Cloud SQL Auth Proxy in CI |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | `SWGR`, `sharedUser`, empty | database login |
| `SWGR_URL_RAW` | the Swissgrid energy data page | page the download links are read from |
| `MLFLOW_TRACKING_URI` | `http://localhost:5001` | MLflow server for training; compose sets `http://mlflow:5001` in the pipeline container |
| `PGADMIN_DEFAULT_EMAIL`, `PGADMIN_DEFAULT_PASSWORD`, `PGADMIN_PORT` | `PGADMIN_PORT=8085` | compose only |
| `ENV_FILE` | `.env` | settings file to load; a named file that does not exist stops the run |
| `MLFLOW_TRACKING_TOKEN` | | ID token for MLflow on Cloud Run; set by the workflows, not needed through the local tunnel |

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
docker compose --profile pipeline run --rm pipeline src.training.weekly
docker compose --profile pipeline run --rm pipeline src.training.nightly

# After a code change, rebuild the image first
docker compose --profile pipeline build pipeline

# Unit tests inside the image
docker build --target test .
```
`.github/workflows/docker_build.yml` builds both images on every pull request to `main`.

## Run locally

Everything on your machine: Postgres, MinIO and MLflow from Docker Compose, settings from `.env`.

```
cp .env.example .env               # once: fill in the passwords
docker compose up -d               # Postgres, MinIO, MLflow (http://localhost:5001), pgAdmin
```

### Ingestion and transformation

```
uv run python -m src.ingestion.energy_balance all     # download, store raw files in MinIO, rows in Postgres
uv run python -m src.ingestion.transform              # clean and feature tables, feature Parquet in MinIO
```

### Training

```
uv run python -m src.training.weekly                  # search, test, register in the local MLflow (about 25 minutes)
uv run python -m src.training.nightly                 # refit the champion, store tomorrow's forecast in Postgres
```

### Baseline, restore check and notebooks

```
uv run python -m src.ingestion.baseline               # persistence MAE from Postgres
uv run python -m src.ingestion.restore_check          # after a rebuild, see Restore check
```

The notebooks in [`notebooks/`](notebooks/) read the local feature store through
`FeatureSnapshotRepository`; open them in VS Code or Jupyter with the project's `.venv` kernel.

## Run against the cloud

The same commands on GCS, Cloud SQL and MLflow on Cloud Run, for repairs, backfills and checks.
The workflows ([Schedule and CI](#schedule-and-ci)) are the normal path. These runs write
production data: a weekly run registers a model version that can become champion, a nightly run
replaces tomorrow's stored forecast.

### One-time setup

```
gcloud auth application-default login           # credentials for the GCS client and the Cloud SQL Auth Proxy
gcloud components install cloud-sql-proxy
cp .env.cloud.example .env.cloud                # fill in POSTGRES_PASSWORD (Cloud SQL password of sharedUser)
```

### Each session

Start the tunnels you need, each in its own terminal, then point the code at `.env.cloud`:

```
cloud-sql-proxy --port 5433 swgr-515212:europe-west6:swgr-pg            # Cloud SQL on 127.0.0.1:5433
gcloud run services proxy mlflow --region europe-west6 --port 5002      # MLflow on http://localhost:5002

$env:ENV_FILE = ".env.cloud"          # PowerShell; back to local: Remove-Item Env:ENV_FILE
export ENV_FILE=.env.cloud            # bash, zsh; back to local: unset ENV_FILE
```

### Ingestion and transformation

Needs the Cloud SQL tunnel.

```
uv run python -m src.ingestion.energy_balance all     # raw files to GCS, rows to Cloud SQL
uv run python -m src.ingestion.transform              # feature tables to Cloud SQL, feature Parquet to GCS
```

### Training

`weekly` needs the MLflow tunnel; `nightly` needs both tunnels.

```
uv run python -m src.training.weekly                  # GCS feature store, registers in MLflow on Cloud Run
uv run python -m src.training.nightly                 # stores tomorrow's forecast in Cloud SQL, logs to MLflow
```

### Baseline and notebooks

```
uv run python -m src.ingestion.baseline               # persistence MAE from Cloud SQL (Cloud SQL tunnel)
```

For the notebooks, set `ENV_FILE` before the kernel starts: start VS Code from the shell above
(`code .`), or run `import os; os.environ["ENV_FILE"] = ".env.cloud"` before the first import.
Both notebooks are pinned to the local snapshot of 29.11.2026; in GCS, snapshots with all
feature columns start on 01.12.2026, so change `snapshot_day` in section 0. The restore check
only runs in [`restore_check.yml`](.github/workflows/restore_check.yml): it rebuilds into an empty
Postgres, which a laptop run against Cloud SQL must not touch.

## Calculate Baseline

```
uv run python -m src.ingestion.baseline

```


MAE on the test period from 01.07.2026, snapshot 29.11.2026 (14,568 rows; the period grows
every day). `baseline.py` prints the two persistence values.

| Baseline | MAE (MW) |
|---|---|
| t-192 (same quarter-hour 2 days ago) | 91.69 |
| t-672 (same quarter-hour 7 days ago) | 90.39 |
| zero forecast (0 MW) | 64.97 |

MS2 reported 96.09 and 94.26 MW on 11,187 rows. Persistence copies a whole day's swings, and
MAE counts a swing at the wrong time twice, so it loses to the zero forecast.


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
| Features | Postgres `features.control_area_features` | Target, lags, day-D aggregates, calendar features; also the 96 rows of D+1 without target, for the nightly forecast |
| Feature store | Object storage `features/control-area-features/date=YYYY-MM-DD/features.parquet` | The full feature table of each run, read by training by date |
| Models | MLflow registry `swissgrid-imbalance` | One version per weekly run; alias `champion` |
| Forecasts | Postgres `forecasts.control_area_imbalance` | One row per quarter-hour and model version: issue time, forecast, MLflow run id. Never rebuilt: an issued forecast cannot be issued again |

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

## Training

```
uv run python -m src.training.weekly                       # search, test, register
uv run python -m src.training.weekly --budget-minutes 5    # short search, for a quick check
uv run python -m src.training.nightly                      # refit the champion, forecast tomorrow

# Both take --as-of YYYY-MM-DD (default: today, UTC) and --no-mlflow
# (no tracking server: nothing is logged, nightly uses the default settings)
```

**Weekly** ([`weekly.py`](src/training/weekly.py), run by `train.yml` on Sundays):
1. Loads the newest feature snapshot from the feature store.
2. Test month: the last whole month before the snapshot day. Folds: the five months before it.
   Every model trains on data up to 22:45 UTC the day before the period it forecasts.
3. Bayesian search ([Optuna](https://optuna.org), 20 minutes) over six LightGBM settings and
   the half-life of the recency weights. Early stopping, pruning of bad trials, a seed check.
4. Fits the chosen settings and the champion's settings up to the test month and scores both
   on it, next to the zero forecast and persistence.
5. Registers a new version of `swissgrid-imbalance`. The champion rule
   ([`promotion.py`](src/training/promotion.py)) moves the `champion` alias: the first run always,
   later runs only with a lower MAE than the champion and at least 1 % skill vs zero.

**Nightly** ([`nightly.py`](src/training/nightly.py), step 7 of `daily_ingest_batch.yml`, after `transform`): refits the champion's
settings on all data up to 22:45, forecasts the 96 quarter-hours of D+1, stores them with issue
time 23:20, model version and MLflow run id, and scores the forecast for yesterday.

| MLflow | Content |
|---|---|
| Experiment `swissgrid-weekly-training` | One run per week: settings, test and fold scores, tables (test comparison, MAE per step and per week, seed check, all trials) |
| Experiment `swissgrid-nightly-refit` | One run per night: champion version, training cutoff, the champion's MAE and skill on its test month (`champion_test_*`), MAE and skill of yesterday's forecast (`yesterday_*`, from the second night on) |
| Model `swissgrid-imbalance`, alias `champion` | One version per weekly run: the LightGBM booster (its own text format); settings, test-month scores and promotion reason as tags |

To start the registry from scratch, delete the registered model `swissgrid-imbalance` in the
MLflow UI. The next weekly run becomes the first champion.

**Result** (snapshot 29.11.2026, [`notebooks/training.ipynb`](notebooks/training.ipynb)): the model
beats persistence by about 25 MW. Against the zero forecast it wins when the imbalance holds a
level over the day (12 to 24 % skill in autumn 2025) and is level in calm months (test period
from 01.07.2026: -0.8 %, -0.6 % in an earlier run of the time-limited search). Weather forecasts for D+1 are the information the features lack; they
are out of scope for this project.

## Schedule and CI

| Workflow | Trigger | What it does |
|---|---|---|
| [`daily_ingest_batch.yml`](.github/workflows/daily_ingest_batch.yml) | every night at 23:07 by cron-job.org, or manually | Unit tests, then `energy_balance all` and `transform` against GCS and Cloud SQL, checks that measured values reach the last 3 hours, then `src.training.nightly`: tomorrow's forecast to Cloud SQL, run logged in MLflow (ID token as in `train.yml`) |
| [`train.yml`](.github/workflows/train.yml) | Sundays 12:00 UTC, or manually (with a budget input) | Unit tests, then `src.training.weekly` on the GCS feature store. Logs to MLflow on Cloud Run with an ID token for the server URL (second `auth` step, sent as `MLFLOW_TRACKING_TOKEN`); runs with `--no-mlflow` while `MLFLOW_TRACKING_URI` is not set |
| [`restore_check.yml`](.github/workflows/restore_check.yml) | pull request to `main`, or manually | Empty Postgres on the runner, rebuild from GCS, restore check. Only reads from GCS |
| [`docker_build.yml`](.github/workflows/docker_build.yml) | pull request to `main`, or manually | Builds the pipeline and MLflow images, runs the unit tests inside the image, starts every entry point |

The nightly job, the restore check and the weekly training share the concurrency group
`swgr-pipeline`, so none of them reads a half-written nightly run.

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
| `MLFLOW_TRACKING_URI` | variable | MLflow server for `train.yml` and step 7 of `daily_ingest_batch.yml` (`terraform output mlflow_url`), also the ID token's audience; unset means `--no-mlflow` |
| `POSTGRES_PASSWORD` | secret | Cloud SQL password of `sharedUser` |

## Infrastructure (Terraform)

The GCP resources are described in [`terraform/`](terraform/). They were first created by hand;
[`imports.tf`](terraform/imports.tf) adopts them without recreating them, and the bucket, the Cloud
SQL instance and both databases carry `prevent_destroy`.

```
cd terraform
gcloud auth application-default login     # once
terraform init
terraform plan                             # must show no change for the imported resources
terraform apply
```

| File | Resources |
|---|---|
| `storage.tf` | Bucket `swgr-515212-swgr` (raw snapshots, feature store, MLflow artifacts) |
| `sql.tf` | Cloud SQL instance `swgr-pg`, databases `swgr` and `mlflow` |
| `github_actions.tf` | How GitHub Actions sign in: service account `gh-pipeline`, Workload Identity pool and provider for this repository, its roles |
| `mlflow.tf` | MLflow on Cloud Run (private, 0 to 1 instances), its image registry, service account, database user and secret, invoker permission for `gh-pipeline` |

The state lives in the versioned bucket `swgr-515212-tfstate`, never in git. The MLflow database
password is ephemeral: Terraform generates it during apply and passes it only to write-only fields
(the SQL user and the Secret Manager secret), so it is not stored in the state either. Raise
`mlflow_db_password_version` to rotate it. Provider versions are pinned in `.terraform.lock.hcl`.

First deployment of MLflow (the image must exist before the service):

```
terraform apply -target="google_artifact_registry_repository.containers"
gcloud auth configure-docker europe-west6-docker.pkg.dev
docker build -t europe-west6-docker.pkg.dev/swgr-515212/containers/mlflow:3.17.0 ../containers/mlflow
docker push europe-west6-docker.pkg.dev/swgr-515212/containers/mlflow:3.17.0
terraform apply
terraform output mlflow_url
```

Open the UI with `gcloud run services proxy mlflow --region europe-west6 --port 5002`, then
http://localhost:5002.

### Servers
| Server | url |
|---|---|
| PostgresSQL | `localhost:5432` from your machine, `postgres:5432` from other containers |
| PGAdmin | http://localhost:8085 |
| Minio Objectstore | http://localhost:9000 (S3 API) |
| MLFlow | http://localhost:5001, `http://mlflow:5001` from other containers |
| development | VS Code, servers are accessible. With above links. |

### Login PGAdmin

Server needs to be loaded manually, if interaction with PostgresSQL DB is required.

| Connection | Address used |
|---|---|
| Your laptop's browser → pgAdmin | `http://localhost:8085` | 
| pgAdmin container → PostgreSQL container | Host `postgres`, port `5432`, user `sharedUser`, password `in .env` | 

# Tests

Run the unit tests for the transformation and the training logic.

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
  changing values after 22:45 must not change any feature of D+1. Data that ends at 22:45 still
  gives all 96 rows of D+1, with the same features as the complete data.
- [`tests/test_training.py`](tests/test_training.py) checks the training periods (22:45 cutoff,
  test month, five contiguous folds), the recency weights, the scores, every branch of the
  champion rule, the single tree count of the search, and that a fit never uses a target after
  its cutoff. Each test was proven by breaking the code on purpose.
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
src/training/
  periods.py          22:45 cutoff, test month, folds (pure)
  weights.py          recency weights (pure)
  evaluation.py       MAE and skill vs zero (pure)
  promotion.py        champion rule (pure)
  models.py           model settings and fit
  search.py           Bayesian search with Optuna
  registry.py         MLflow tracking and registry, the only module that uses MLflow
  inputs.py           feature snapshot, content hash, git commit
  weekly.py           weekly training run
  nightly.py          nightly refit and forecast
tests/                unit tests and test data
containers/           MLflow image, Postgres init script
notebooks/            exploration (download, baseline, training)
ui/                   placeholder for the M4 UI
docs/                 proposals and milestone summaries
.github/workflows/    nightly pipeline, weekly training, restore check, Docker build
terraform/            GCP resources: bucket, Cloud SQL, service account, Workload Identity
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
- [MLflow model registry](https://mlflow.org/docs/latest/ml/model-registry/): versions and the `champion` alias
- [Optuna](https://optuna.org): the Bayesian search of the weekly training
- [LightGBM parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html): the settings the search tunes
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

**Deliverable**: training pipeline
1. Reads features from the MS2 feature store
2. Trains and evaluates a model, reproducibly and without leakage
3. Experiment tracking (MLflow)
4. Registers the best model in a model registry
5. Auto-retrain trigger (GitHub Actions)

*ALSO IN THE REPO*
– Summary of what you have achieved in this milestone
– Response to MS2 reviewer comments

## M4 Live system

Due: 10.01.2027
