"""Where stored data lives. The only module that knows object keys and table names.

Raw snapshots (bucket `raw`): every Swissgrid download, byte for byte.
    control-area-balance/date=YYYY-MM-DD/<source_key>.csv
    quarantine/control-area-balance/date=YYYY-MM-DD/<source_key>.csv  (failed the content check)
Feature snapshots (bucket `features`): the full feature table per run date.
    control-area-features/date=YYYY-MM-DD/features.parquet

Object storage is the source of truth. Postgres holds working copies that
`energy_balance rebuild` can recreate from the raw snapshots.
Issued forecasts (Postgres `forecasts.control_area_imbalance`, ForecastRepository)
are the exception: a forecast cannot be issued again after the fact, so that
table is its own record and is never rebuilt.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd
from psycopg2.extensions import connection

from .config import FEATURES_BUCKET, RAW_BUCKET
from .storage import ObjectStore

RAW_PREFIX = "control-area-balance/"
QUARANTINE_PREFIX = "quarantine/"
FEATURES_PREFIX = "control-area-features/"
FEATURE_TABLE = "features.control_area_features"
FORECAST_TABLE = "forecasts.control_area_imbalance"

_RAW_KEY = re.compile(r"^control-area-balance/date=(\d{4}-\d{2}-\d{2})/(.+)\.csv$")
_FEATURE_KEY = re.compile(r"^control-area-features/date=(\d{4}-\d{2}-\d{2})/features\.parquet$")


def snapshot_kind(source_key: str) -> str:
    """'daily-2026-11-20' -> 'daily'; yearly keys ('2026') are their own kind."""
    return "daily" if source_key.startswith("daily") else source_key


def source_file_for(source_key: str) -> str:
    """File name Swissgrid publishes for a source key."""
    kind = snapshot_kind(source_key)
    return f"control-area-balance-{kind}.csv"


@dataclass(frozen=True)
class RawSnapshot:
    key: str
    source_key: str  # 'daily-YYYY-MM-DD' or a year ('2026')
    day: date        # run date the snapshot was downloaded on
    created: datetime

    @property
    def kind(self) -> str:
        return snapshot_kind(self.source_key)


class RawSnapshotRepository:
    def __init__(self, store: ObjectStore) -> None:
        self._store = store

    @staticmethod
    def _key(source_key: str, day: date) -> str:
        return f"{RAW_PREFIX}date={day.isoformat()}/{source_key}.csv"

    def save(self, source_key: str, day: date, data: bytes) -> str:
        key = self._key(source_key, day)
        self._store.ensure_bucket(RAW_BUCKET)
        self._store.put(RAW_BUCKET, key, data)
        return key

    def quarantine(self, source_key: str, day: date, data: bytes) -> str:
        """Keep a rejected download: the daily file is a rolling window and
        cannot be fetched again, so even suspicious bytes are worth keeping."""
        key = QUARANTINE_PREFIX + self._key(source_key, day)
        self._store.ensure_bucket(RAW_BUCKET)
        self._store.put(RAW_BUCKET, key, data)
        return key

    def list_snapshots(self) -> list[RawSnapshot]:
        """All accepted snapshots, oldest first."""
        out = []
        for obj in self._store.list(RAW_BUCKET, RAW_PREFIX):
            if m := _RAW_KEY.match(obj.key):
                out.append(RawSnapshot(obj.key, m.group(2), date.fromisoformat(m.group(1)), obj.created))
        return sorted(out, key=lambda s: s.created)

    def latest(self, kind: str) -> RawSnapshot | None:
        matching = [s for s in self.list_snapshots() if s.kind == kind]
        return matching[-1] if matching else None

    def read(self, snapshot: RawSnapshot) -> bytes:
        return self._store.get(RAW_BUCKET, snapshot.key)


class FeatureSnapshotRepository:
    def __init__(self, store: ObjectStore) -> None:
        self._store = store

    @staticmethod
    def _key(day: date) -> str:
        return f"{FEATURES_PREFIX}date={day.isoformat()}/features.parquet"

    def save(self, day: date, features: pd.DataFrame) -> str:
        buf = io.BytesIO()
        features.to_parquet(buf)
        key = self._key(day)
        self._store.ensure_bucket(FEATURES_BUCKET)
        self._store.put(FEATURES_BUCKET, key, buf.getvalue(), content_type="application/vnd.apache.parquet")
        return key

    def dates(self) -> list[date]:
        """Run dates with a stored feature table, oldest first."""
        found = (_FEATURE_KEY.match(o.key) for o in self._store.list(FEATURES_BUCKET, FEATURES_PREFIX))
        return sorted(date.fromisoformat(m.group(1)) for m in found if m)

    def load(self, day: date | None = None) -> pd.DataFrame:
        """Feature table as stored on `day`; the newest one if day is None."""
        if day is None:
            stored = self.dates()
            if not stored:
                raise LookupError("no feature snapshot stored yet; run the daily job first")
            day = stored[-1]
        return pd.read_parquet(io.BytesIO(self._store.get(FEATURES_BUCKET, self._key(day))))


def read_feature_table(conn: connection) -> pd.DataFrame:
    """Current feature table from Postgres, indexed by ts_utc."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT * FROM {FEATURE_TABLE} ORDER BY ts_utc")
        columns = [c.name for c in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=columns)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df.set_index("ts_utc")


def raw_row_count(conn: connection, source_key: str) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM raw.control_area_balance WHERE source_key = %s", (source_key,))
        return cur.fetchone()[0]


class ForecastRepository:
    """Issued forecasts, one row per quarter-hour and model (table in db.py DDL)."""

    def __init__(self, conn: connection) -> None:
        self._conn = conn

    def save(self, issue_time: pd.Timestamp, forecast: pd.Series, model_name: str,
             model_version: str, run_id: str | None) -> int:
        """forecast: MW indexed by target quarter-hour (UTC). A rerun for the same
        issue time and model replaces its rows instead of adding duplicates."""
        from psycopg2.extras import execute_values

        rows = [(issue_time, ts, float(mw), model_name, model_version, run_id) for ts, mw in forecast.items()]
        with self._conn.cursor() as cur:
            execute_values(
                cur,
                f"INSERT INTO {FORECAST_TABLE} "
                "(issue_time, target_ts, forecast_mw, model_name, model_version, run_id) VALUES %s "
                "ON CONFLICT (issue_time, target_ts, model_name, model_version) DO UPDATE "
                "SET forecast_mw = EXCLUDED.forecast_mw, run_id = EXCLUDED.run_id, created_at = now()",
                rows,
            )
        self._conn.commit()
        return len(rows)

    def for_target_day(self, day: date) -> pd.Series:
        """The newest issued forecast for each quarter-hour of `day` (UTC), in MW."""
        start = pd.Timestamp(day.isoformat(), tz="UTC")
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT DISTINCT ON (target_ts) target_ts, forecast_mw FROM {FORECAST_TABLE} "
                "WHERE target_ts >= %s AND target_ts < %s ORDER BY target_ts, created_at DESC",
                (start, start + pd.Timedelta(days=1)),
            )
            rows = cur.fetchall()
        if not rows:
            return pd.Series(dtype=float, name="forecast_mw")
        index = pd.to_datetime([r[0] for r in rows], utc=True)
        return pd.Series([r[1] for r in rows], index=index, name="forecast_mw")
