"""Restore check (MS2 review A1/B1): a fresh job reads back what earlier runs stored.

Runs after `energy_balance rebuild` and `transform --no-export` on an empty
Postgres (.github/workflows/restore_check.yml) and checks:
1. The oldest stored daily snapshot reads back from object storage, and all of
   its rows are in raw.control_area_balance.
2. The newest stored feature table reads back, and the features rebuilt from
   the raw snapshots equal it on every row it covers.
Exits 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .checks import parse_rows
from .db import get_conn
from .repository import (
    FeatureSnapshotRepository,
    RawSnapshotRepository,
    raw_row_count,
    read_feature_table,
)
from .storage import get_client


def compare_features(stored: pd.DataFrame, rebuilt: pd.DataFrame) -> list[str]:
    """Differences between a stored feature table and a rebuilt one, on the
    stored rows. Empty list = equal (NaN equals NaN)."""
    problems = []
    missing_rows = stored.index.difference(rebuilt.index)
    if len(missing_rows):
        problems.append(f"{len(missing_rows)} stored rows missing after rebuild, first {missing_rows[0]}")
    missing_cols = sorted(set(stored.columns) - set(rebuilt.columns))
    if missing_cols:
        problems.append(f"columns missing after rebuild: {missing_cols}")
    common = stored.index.intersection(rebuilt.index)
    for col in sorted(set(stored.columns) & set(rebuilt.columns)):
        a = stored.loc[common, col].astype(float)
        b = rebuilt.loc[common, col].astype(float)
        differs = ~((a == b) | (a.isna() & b.isna()))
        if differs.any():
            problems.append(f"{col}: {int(differs.sum())} values differ, first at {differs[differs].index[0]}")
    return problems


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    store = get_client()
    raw_repo = RawSnapshotRepository(store)
    feature_repo = FeatureSnapshotRepository(store)
    problems: list[str] = []

    dailies = [s for s in raw_repo.list_snapshots() if s.kind == "daily"]
    if not dailies:
        return _report(["no daily snapshot stored"])
    oldest = dailies[0]
    stored_rows = len(parse_rows(raw_repo.read(oldest)))

    stored_dates = feature_repo.dates()
    if not stored_dates:
        return _report(["no feature snapshot stored"])
    stored = feature_repo.load(stored_dates[-1])

    conn = get_conn()
    try:
        loaded_rows = raw_row_count(conn, oldest.source_key)
        rebuilt = read_feature_table(conn)
    finally:
        conn.close()

    print(f"oldest daily snapshot: {oldest.key} ({stored_rows} rows stored, {loaded_rows} rows in Postgres)")
    if loaded_rows != stored_rows:
        problems.append(f"{oldest.source_key}: {stored_rows} rows stored but {loaded_rows} loaded")

    print(f"feature snapshots stored: {len(stored_dates)} ({stored_dates[0]} to {stored_dates[-1]})")
    print(f"newest feature table: {len(stored)} rows, {stored.index.min()} to {stored.index.max()}")
    problems += compare_features(stored, rebuilt)
    return _report(problems)


def _report(problems: list[str]) -> int:
    for p in problems:
        print(f"FAIL {p}", file=sys.stderr)
    print("restore check: " + ("FAILED" if problems else "ok"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
