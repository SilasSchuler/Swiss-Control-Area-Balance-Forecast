"""Transform raw.control_area_balance -> clean + features tables.

Issue time T = 23:20 UTC on day D. The model forecasts all 96 quarter-hours
of D+1 in one pass. The last value known at T is about 22:45 on D, so the
last step of D+1 (23:45) is 100 quarter-hours later. A lag that is the same
for all steps must therefore be >= MIN_LAG. Shorter lags (lag 96) and day-D
aggregates are allowed only where build_features masks them per step.
tests/test_transform.py checks every feature column against this rule.

The feature table runs to 23:45 on the day after the newest measured value: the
nightly forecast for D+1 needs its feature rows before any value of D+1 exists.
Those rows have no target (NaN); training skips them.

Tables written (full refresh, safe to re-run):
  clean.control_area_balance      ts_utc, imbalance, price
  features.control_area_features  ts_utc, target, FEATURE_COLUMNS
Feature snapshot written to object storage (the feature store, see repository.py):
  features/control-area-features/date=YYYY-MM-DD/features.parquet
  --no-export skips it, so a restore check never overwrites a stored table.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from .db import IngestionRun, get_conn

import pandas as pd

LOCAL_TZ = "Europe/Zurich"
FREQ = "15min"


ISSUE_TIME_UTC = "23:20"       # forecast issued on day D at this time
LAST_KNOWN_UTC = "22:45"       # newest quarter-hour published by then
HORIZON_STEPS = 96             # all of D+1
MIN_LAG = HORIZON_STEPS + 4    # 22:45 -> 23:45 is 4 steps, so 100
STEPS_PER_DAY = 96
_hour, _minute = map(int, LAST_KNOWN_UTC.split(":"))
STEPS_KNOWN_ON_D = _hour * 4 + _minute // 15 + 1   # 00:00 .. 22:45 = 92 steps


LAGS = (192, 672)      # 2 days and 7 days, both >= MIN_LAG, valid for every step

# Model inputs, in table order. Training (src/training) reads this list instead of
# "every column but target", so a new column only becomes an input when it is added here.
FEATURE_COLUMNS = (
    *(f"{kind}_lag{lag}" for lag in LAGS for kind in ("imbalance", "price")),
    "imbalance_lag96",
    "imbalance_same_qh_mean7",
    "issue_day_mean",
    "issue_day_max",
    "issue_day_last",
    "step_of_horizon",
    "quarter_of_day",
    "day_of_week",
    "month",
)

# Column names differ between the yearly files, pick the first one present.
TS_COLUMNS = ["Date Time [UTC]", "Date Time"]
IMBALANCE_COLUMNS = [
    "Total System Imbalance",
    "Total System Imbalance (Positiv = long / Negativ = short)",
]
PRICE_COLUMNS = ["AE-Preis", "AE-Preis per 2026"]  # 2024 has only long/short -> no price


def _first_present(keys, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in keys:
            return name
    return None


def canonicalise(raw_rows: list[tuple]) -> pd.DataFrame:
    """raw_rows: (source_key, loaded_at, payload dict), in file order.

    Returns one row per raw row: ts_utc, imbalance, price, loaded_at, is_daily.
    """
    by_key: dict[str, list[tuple]] = {}
    for source_key, loaded_at, payload in raw_rows:
        by_key.setdefault(source_key, []).append((loaded_at, payload))

    frames = []
    for source_key, items in by_key.items():
        keys = items[0][1].keys()
        ts_col = _first_present(keys, TS_COLUMNS)
        imb_col = _first_present(keys, IMBALANCE_COLUMNS)
        price_col = _first_present(keys, PRICE_COLUMNS)
        if ts_col is None or imb_col is None:
            raise ValueError(f"{source_key}: timestamp or imbalance column not found")

        ts = pd.to_datetime(
            pd.Series([p[ts_col] for _, p in items]), format="%d.%m.%Y %H:%M"
        )
        if ts_col == "Date Time [UTC]":
            ts = ts.dt.tz_localize("UTC")
        else:
            # No [UTC] label: Zurich local time. 'infer' resolves the time shift double hour in October because rows are in file order.
            ts = ts.dt.tz_localize(LOCAL_TZ, ambiguous="infer").dt.tz_convert("UTC")

        def num(col: str | None) -> pd.Series:
            if col is None:
                return pd.Series(float("nan"), index=ts.index)
            return pd.to_numeric(pd.Series([p[col] for _, p in items]), errors="coerce").astype(float)

        frames.append(pd.DataFrame(
                {
                    "ts_utc": ts,
                    "imbalance": num(imb_col),
                    "price": num(price_col),
                    "loaded_at": [loaded for loaded, _ in items],
                    "is_daily": source_key.startswith("daily"),
                }))
    return pd.concat(frames, ignore_index=True)


def build_clean(raw_rows: list[tuple]) -> pd.DataFrame:
    """One row per quarter-hour on a complete 15-min UTC grid (gaps become NaN)."""
    df = canonicalise(raw_rows)
    
    # Yearly files hold corrected values, so they win over daily snapshots.
    # Among daily snapshots the newest wins. Raw snapshots stay in raw.* 
    # the first-published values can always be reconstructed.
    df = df.sort_values(["ts_utc", "is_daily", "loaded_at"], ascending=[True, False, True])
    df = df.drop_duplicates("ts_utc", keep="last").set_index("ts_utc")
    grid = pd.date_range(df.index.min(), df.index.max(), freq=FREQ)
    return df[["imbalance", "price"]].reindex(grid).rename_axis("ts_utc")


def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Features for every quarter-hour t, as known at the issue time of t's day.

    t lies on day D+1 (UTC); the forecast for it is issued on D at 23:20 and
    sees values up to 22:45 on D. `clean` must be a complete 15-min grid
    (build_clean), so shift(n) means exactly n quarter-hours earlier.
    """
    if min(LAGS) < MIN_LAG:
        raise ValueError(f"LAGS must all be >= MIN_LAG ({MIN_LAG})")
    # Extend to 23:45 on the day after the newest value, so the forecast day has rows.
    end = clean.index.max().normalize() + pd.Timedelta(days=2) - pd.Timedelta(FREQ)
    clean = clean.reindex(pd.date_range(clean.index.min(), end, freq=FREQ, name=clean.index.name))
    imbalance = clean["imbalance"]
    step = clean.index.hour * 4 + clean.index.minute // 15  # 0..95 within the UTC day
    known_on_d = step < STEPS_KNOWN_ON_D

    out = pd.DataFrame(index=clean.index)
    out["target"] = imbalance
    for lag in LAGS:
        out[f"imbalance_lag{lag}"] = imbalance.shift(lag)
        out[f"price_lag{lag}"] = clean["price"].shift(lag)

    # Per-horizon lag (E2): the same quarter-hour on D exists at issue time only
    # up to 22:45, so steps 23:00 to 23:45 of D+1 get NaN instead of a leak.
    out["imbalance_lag96"] = imbalance.shift(STEPS_PER_DAY).where(known_on_d)
    # Same quarter-hour on D-1 .. D-7: lag 192 .. 768, known for every step.
    out["imbalance_same_qh_mean7"] = pd.concat(
        [imbalance.shift(STEPS_PER_DAY * k) for k in range(2, 9)], axis=1
    ).mean(axis=1)
    # Level of day D up to 22:45, the freshest information at issue time.
    # "last" is the newest non-missing value, normally the one at 22:45.
    known = imbalance[known_on_d]
    by_day = known.groupby(known.index.normalize()).agg(["mean", "max", "last"])
    issue_day = clean.index.normalize() - pd.Timedelta(days=1)
    for stat in by_day.columns:
        out[f"issue_day_{stat}"] = by_day[stat].reindex(issue_day).to_numpy()

    out["step_of_horizon"] = step  # UTC position in D+1; lag96 is NaN from step 92
    local = clean.index.tz_convert(LOCAL_TZ)
    out["quarter_of_day"] = local.hour * 4 + local.minute // 15
    out["day_of_week"] = local.dayofweek
    out["month"] = local.month
    return out[["target", *FEATURE_COLUMNS]]


def replace_table(conn, table: str, df: pd.DataFrame) -> None:
    """Full refresh: drop, create from the DataFrame dtypes, insert."""
    from psycopg2.extras import execute_values

    df = df.reset_index()
    kind_to_sql = {"M": "TIMESTAMPTZ", "f": "DOUBLE PRECISION"}
    columns = ", ".join(f'"{c}" {kind_to_sql.get(t.kind, "INTEGER")}' for c, t in df.dtypes.items())
    names = ", ".join(f'"{c}"' for c in df.columns)
    data = df.astype(object).where(df.notna(), None)
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {table}")
        cur.execute(f"CREATE TABLE {table} ({columns}, PRIMARY KEY (ts_utc))")
        execute_values(
            cur,
            f"INSERT INTO {table} ({names}) VALUES %s",
            list(data.itertuples(index=False, name=None)),
            page_size=5000,
        )
    conn.commit()


def main(today: date | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--no-export", action="store_true", help="do not write the feature snapshot to object storage")
    args = p.parse_args()

    from .repository import FeatureSnapshotRepository
    from .storage import get_client

    today = today or datetime.now(timezone.utc).date()
    conn = get_conn()
    try:
        with IngestionRun(conn, "swissgrid_transform", "full", snapshot_date=today) as run:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT source_key, loaded_at, payload "
                    "FROM raw.control_area_balance ORDER BY id"
                )
                raw_rows = cur.fetchall()
                cur.execute("CREATE SCHEMA IF NOT EXISTS clean")
                cur.execute("CREATE SCHEMA IF NOT EXISTS features")
            conn.commit()

            clean = build_clean(raw_rows)
            features = build_features(clean)
            replace_table(conn, "clean.control_area_balance", clean)
            replace_table(conn, "features.control_area_features", features)
            exported = "not exported" if args.no_export else (
                FeatureSnapshotRepository(get_client()).save(today, features)
            )

            run.rows_loaded = len(features)
            run.message = (
                f"{clean.index.min()} to {clean.index.max()}; "
                f"missing imbalance: {int(clean['imbalance'].isna().sum())}, "
                f"missing price: {int(clean['price'].isna().sum())}; {exported}"
            )
        print(f"transform: ok, {len(features)} rows, {run.message}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
