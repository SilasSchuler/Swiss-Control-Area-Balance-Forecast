"""Postgres helpers: connection, raw-schema DDL, ingestion run logging."""

from __future__ import annotations

import traceback
from datetime import date, datetime, timezone
from types import TracebackType

import psycopg2
from psycopg2.extensions import connection

from .config import SETTINGS

DDL = """    
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;

CREATE TABLE IF NOT EXISTS raw.ingestion_log (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT        NOT NULL,
    mode          TEXT        NOT NULL,
    snapshot_date DATE,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    status        TEXT        NOT NULL,
    rows_loaded   INTEGER,
    message       TEXT
);

-- One row per forecast quarter-hour and model (MS1 B1/B2). A new model is a new
-- model_name / model_version value, not a new table. Written by src.training.nightly
-- through ForecastRepository.
CREATE SCHEMA IF NOT EXISTS forecasts;
CREATE TABLE IF NOT EXISTS forecasts.control_area_imbalance (
    issue_time    TIMESTAMPTZ      NOT NULL,
    target_ts     TIMESTAMPTZ      NOT NULL,
    forecast_mw   DOUBLE PRECISION NOT NULL,
    model_name    TEXT             NOT NULL,
    model_version TEXT             NOT NULL,
    run_id        TEXT,
    created_at    TIMESTAMPTZ      NOT NULL DEFAULT now(),
    PRIMARY KEY (issue_time, target_ts, model_name, model_version)
);
"""


def get_conn() -> connection:
    conn = psycopg2.connect(
        host=SETTINGS.postgres_host,
        port=SETTINGS.postgres_port,
        dbname=SETTINGS.postgres_db,
        user=SETTINGS.postgres_user,
        password=SETTINGS.postgres_password,
    )
    conn.autocommit = False
    return conn


def ensure_schema(conn: connection) -> None:
    with conn.cursor() as cur:
        cur.execute(DDL)
    conn.commit()



class IngestionRun:
    """Context manager that records one pipeline run in raw.ingestion_log.

    Usage:
        with IngestionRun(conn, source="gpu_deals", mode="daily", snapshot_date=d) as run:
            ... do the work ...
            run.rows_loaded = n
            run.message = "optional note"
    On exception the run is marked 'failed' with the traceback as message.
    """

    def __init__(self, conn: connection, source: str, mode: str, snapshot_date: date | None = None) -> None:
        self.conn = conn
        self.source = source
        self.mode = mode
        self.snapshot_date = snapshot_date or datetime.now(timezone.utc).date()
        self.rows_loaded: int | None = None
        self.message: str | None = None
        self._log_id: int | None = None

    def __enter__(self) -> "IngestionRun":
        with self.conn.cursor() as cur:
            
            # Figure out what to log now.
            cur.execute("""
                INSERT INTO raw.ingestion_log (source, mode, snapshot_date, status)
                VALUES (%s, %s, %s, 'running')
                RETURNING id
                """,
                (self.source, self.mode, self.snapshot_date),)
            self._log_id = cur.fetchone()[0]
        self.conn.commit()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None,) -> bool:
        if exc_type is not None:
            self.conn.rollback()
        status = "success" if exc_type is None else "failed"
        message = self.message
        if exc_val is not None:
            message = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))[-4000:]
        with self.conn.cursor() as cur:
            cur.execute("""
                UPDATE raw.ingestion_log
                   SET finished_at = now(), status = %s, rows_loaded = %s, message = %s
                 WHERE id = %s
                """,
                (status, self.rows_loaded, message, self._log_id),)
        self.conn.commit()
        return False  # never swallow exceptions
