"""SWGR control area balance ingestion
source: https://www.swissgrid.ch/en/home/customers/topics/energy-data-ch.html

Modes:
  daily    - download control-area-balance-daily.csv
  backfill - download the yearly files (control-area-balance-YYYY.csv)
  all      - both, daily first
  rebuild  - no download: reload every stored raw snapshot from object
             storage into Postgres (fresh database, lost table, new runner)

Every download is checked (checks.py) and then lands twice:
  1. object storage  raw/control-area-balance/date=YYYY-MM-DD/<key>.csv (untouched bytes)
  2. Postgres        raw.control_area_balance (one JSONB row per CSV row)
A download with the same SHA-256 as the previous stored snapshot is not stored
again. A rejected download goes to raw/quarantine/... and is not loaded.

Idempotent: each source_key (daily-YYYY-MM-DD, 2026, ...) is loaded as
DELETE + INSERT in a single transaction. Re-running never duplicates rows.
Daily and yearly files overlap in time; dedupe in the transform step.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, datetime, timezone
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from psycopg2.extensions import connection
from psycopg2.extras import Json, execute_values
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .checks import SnapshotCheckPolicy, SnapshotRejected, parse_rows
from .config import SETTINGS
from .db import IngestionRun, ensure_schema, get_conn
from .repository import RawSnapshotRepository, snapshot_kind, source_file_for
from .storage import get_client

SOURCE = "swissgrid_balance"
PAGE_URL = SETTINGS.swgr_url_raw
YEARLY = re.compile(r"control-area-balance-(\d{4})\.csv")
MIN_YEAR = 2024

DDL = """
CREATE SCHEMA IF NOT EXISTS raw;
CREATE TABLE IF NOT EXISTS raw.control_area_balance (
    id          BIGSERIAL PRIMARY KEY,
    source_key  TEXT NOT NULL,
    source_file TEXT NOT NULL,
    loaded_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    payload     JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS control_area_balance_source_key_idx
    ON raw.control_area_balance (source_key);
"""


def http_session() -> requests.Session:
    """Retries connection errors and 429/5xx up to 5 times, waiting 0, 4, 8,
    16, 32 s (urllib3 retries the first failure at once). About a minute in
    total, well inside the job's 15-minute timeout."""
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


SESSION = http_session()


# ------------------------------------------------------------- discover

def discover_urls() -> dict[str, str]:
    response = SESSION.get(PAGE_URL, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")

    found = {}
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "control-area-balance-daily.csv" in href:
            found["daily"] = urljoin(PAGE_URL, href)
        elif (m := YEARLY.search(href)) and int(m.group(1)) >= MIN_YEAR:
            found[m.group(1)] = urljoin(PAGE_URL, href)
    if "daily" not in found or len(found) < 2:
        raise RuntimeError(f"Links missing, got {sorted(found)}; page layout changed?")
    return found


def fetch_file(url: str) -> bytes:
    resp = SESSION.get(url, timeout=60)
    resp.raise_for_status()
    return resp.content


# ----------------------------------------------------------------- load

def ensure_raw_table(conn: connection) -> None:
    ensure_schema(conn)
    with conn.cursor() as cur:
        cur.execute(DDL)
    conn.commit()


def replace_snapshot_rows(
    conn: connection, source_key: str, source_file: str, rows: list[dict], loaded_at: datetime
) -> None:
    """DELETE + INSERT one source_key. loaded_at decides which daily snapshot
    wins in build_clean, so a rebuild passes the original download time."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM raw.control_area_balance WHERE source_key = %s", (source_key,))
        execute_values(cur,
            "INSERT INTO raw.control_area_balance "
            "(source_key, source_file, loaded_at, payload) VALUES %s",
            [(source_key, source_file, loaded_at, Json(r)) for r in rows],
            page_size=1000,)
    conn.commit()


def load_file(key: str, url: str, mode: str, today: date) -> None:
    """Download, check, store and load one file. Raises on hard errors."""
    source_key = f"daily-{today.isoformat()}" if key == "daily" else key
    source_file = url.rsplit("/", 1)[-1]
    repo = RawSnapshotRepository(get_client())

    conn = get_conn()
    try:
        ensure_raw_table(conn)
        with IngestionRun(conn, SOURCE, mode, snapshot_date=today) as run:
            raw_bytes = fetch_file(url)
            previous = repo.latest(snapshot_kind(source_key))
            check = SnapshotCheckPolicy().decide(
                snapshot_kind(source_key), raw_bytes, repo.read(previous) if previous else None
            )
            if not check.ok:
                stored = repo.quarantine(source_key, today, raw_bytes)
                raise SnapshotRejected(f"{source_file} rejected ({check.summary()}), kept as {stored}")
            if not check.unchanged:
                repo.save(source_key, today, raw_bytes)

            replace_snapshot_rows(conn, source_key, source_file, parse_rows(raw_bytes), datetime.now(timezone.utc))
            run.rows_loaded = check.rows
            run.message = check.summary()
        print(f"  {source_key}: {check.summary()}")
    finally:
        conn.close()


# ---------------------------------------------------------------- modes

def load_all(items: list[tuple[str, str]], today: date) -> list[str]:
    """Load every file even if one fails, so a broken yearly file cannot cost
    the daily snapshot. Returns the failures."""
    failures = []
    for key, url in items:
        try:
            load_file(key, url, "daily" if key == "daily" else "backfill", today)
        except Exception as exc:  # noqa: BLE001  reported below, run still fails
            print(f"  {key}: FAILED {exc}", file=sys.stderr)
            failures.append(f"{key}: {exc}")
    return failures


def mode_rebuild() -> None:
    """Reload Postgres from the stored raw snapshots. The same yearly key is
    stored on many dates; DELETE + INSERT per source_key keeps only one, so
    only the newest copy of each key is loaded."""
    repo = RawSnapshotRepository(get_client())
    newest = {s.source_key: s for s in repo.list_snapshots()}  # oldest first, so the last one wins
    if not newest:
        raise LookupError("no raw snapshots in object storage")

    conn = get_conn()
    try:
        ensure_raw_table(conn)
        for snap in sorted(newest.values(), key=lambda s: s.created):
            with IngestionRun(conn, SOURCE, "rebuild", snapshot_date=snap.day) as run:
                rows = parse_rows(repo.read(snap))
                replace_snapshot_rows(conn, snap.source_key, source_file_for(snap.source_key), rows, snap.created)
                run.rows_loaded = len(rows)
                run.message = f"from {snap.key}"
            print(f"  {snap.source_key}: {len(rows)} rows from {snap.key}")
    finally:
        conn.close()
    print(f"rebuild: ok, {len(newest)} snapshots")


# ------------------------------------------------------------------ cli

def main(today: date | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["daily", "backfill", "all", "rebuild"])
    args = p.parse_args()

    if args.mode == "rebuild":
        mode_rebuild()
        return 0

    today = today or datetime.now(timezone.utc).date()
    urls = discover_urls()
    items = []
    if args.mode in ("daily", "all"):
        items.append(("daily", urls["daily"]))
    if args.mode in ("backfill", "all"):
        items += [(k, u) for k, u in urls.items() if k != "daily"]

    failures = load_all(items, today)
    if failures:
        print(f"{len(failures)} of {len(items)} files failed", file=sys.stderr)
        return 1
    print(f"{args.mode}: ok, {len(items)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
