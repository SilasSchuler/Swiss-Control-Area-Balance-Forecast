"""Tests for transform.py.

Test files in tests/data (see tests/data/README.md), two-week slices of the real
Swissgrid 2025 yearly file in Zurich local time:
  swissgrid-2025-spring.csv         24.03 to 06.04, the spring DST change
  swissgrid-2025-autumn.csv         20.10 to 02.11, the autumn DST change
  swissgrid-2025-autumn-errors.csv  the autumn slice with known errors injected
"""

from datetime import date
from functools import cache
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.transform import FEATURE_COLUMNS, LAGS, MIN_LAG, build_clean, build_features

LOADED = pd.Timestamp("2026-10-25 12:00", tz="UTC")
DATA = Path(__file__).parent / "data"
SPRING_FILE = DATA / "swissgrid-2025-spring.csv"
AUTUMN_FILE = DATA / "swissgrid-2025-autumn.csv"
ERROR_FILE = DATA / "swissgrid-2025-autumn-errors.csv"


def rows_from(path: Path) -> list[tuple]:
    df = pd.read_csv(path, dtype=str, delimiter=";", encoding="utf-8", keep_default_na=False)
    return [("2025", LOADED, rec) for rec in df.to_dict("records")]


@cache
def clean_of(path: Path) -> pd.DataFrame:
    return build_clean(rows_from(path))


@pytest.mark.parametrize(
    ("path", "dst_day", "dst_rows"),
    [
        (SPRING_FILE, date(2025, 3, 30), 92),
        (AUTUMN_FILE, date(2025, 10, 26), 100),
        (ERROR_FILE, date(2025, 10, 26), 100),
    ],
    ids=["spring", "autumn", "autumn-errors"],
)
def test_two_week_slice_grid_and_dst_day(path, dst_day, dst_rows):
    """Zurich local time converts to a full UTC grid with no gaps or duplicates:
    13 days of 96 quarter-hours and the DST day with 92 (spring) or 100
    (autumn). Holds for the error file too: deleted rows become NaN slots, a
    duplicate collapses to one row."""
    clean = clean_of(path)
    assert len(clean) == 13 * 96 + dst_rows
    assert clean.index.is_unique and clean.index.is_monotonic_increasing
    per_day = pd.Series(clean.index.tz_convert("Europe/Zurich").date).value_counts()
    assert len(per_day) == 14
    assert per_day[dst_day] == dst_rows
    assert (per_day.drop(dst_day) == 96).all()


def test_features_use_earlier_values_only():
    """Real autumn slice: each lag feature equals the value from exactly that
    many steps earlier, across the DST change, the target is the unshifted
    value, and no raw inputs remain."""
    clean = clean_of(AUTUMN_FILE)
    feats = build_features(clean)
    t = pd.Timestamp("2025-11-01 12:00", tz="UTC")
    for lag in LAGS:
        earlier = t - pd.Timedelta(minutes=15 * lag)
        assert feats.loc[t, f"imbalance_lag{lag}"] == clean.loc[earlier, "imbalance"]
    assert feats.loc[t, "target"] == clean.loc[t, "imbalance"]
    assert "imbalance" not in feats.columns and "price" not in feats.columns


# Error file (tests/data/README.md). Expected results in UTC: Zurich is UTC+2
# until 26.10 and UTC+1 after.
def utc(local: str) -> pd.Timestamp:
    return pd.Timestamp(local, tz="Europe/Zurich").tz_convert("UTC")


def local_range(start: str, periods: int) -> list[pd.Timestamp]:
    return list(pd.date_range(utc(start), periods=periods, freq="15min"))


FIRST_AUTUMN_0215 = pd.Timestamp("2025-10-26 00:15", tz="UTC")  # 02:15 CEST, first pass
MISSING_BOTH = [
    utc("2025-10-21 12:45"),                  # both cells empty
    *local_range("2025-10-23 00:00", 4),      # first hour of the day deleted
    utc("2025-10-24 06:00"),                  # timestamp cell empty
    FIRST_AUTUMN_0215,                        # one row of the double hour deleted
    *local_range("2025-10-29 00:00", 96),     # whole day deleted
]
MISSING_IMBALANCE = {utc("2025-10-21 12:00"), utc("2025-10-21 12:15"), *MISSING_BOTH}
MISSING_PRICE = {utc("2025-10-21 12:30"), *MISSING_BOTH}
DUPLICATE = utc("2025-10-23 10:00")          # second copy has imbalance 999


def test_error_file_bad_values_become_nan_and_nothing_else_changes():
    """Empty cells, text, deleted rows and a row without timestamp each become
    NaN at exactly their quarter-hour. Every other value equals the clean slice,
    so no error spills into a neighbouring row."""
    clean, errors = clean_of(AUTUMN_FILE), clean_of(ERROR_FILE)
    assert set(errors.index[errors["imbalance"].isna()]) == MISSING_IMBALANCE
    assert set(errors.index[errors["price"].isna()]) == MISSING_PRICE

    untouched = ~errors.index.isin([*MISSING_IMBALANCE, *MISSING_PRICE, DUPLICATE])
    pd.testing.assert_frame_equal(errors[untouched], clean[untouched])


def test_error_file_duplicate_timestamp_keeps_later_row():
    """A quarter-hour listed twice in one file ends up as one row with the
    values of the later line."""
    clean, errors = clean_of(AUTUMN_FILE), clean_of(ERROR_FILE)
    assert errors.loc[DUPLICATE, "imbalance"] == 999
    assert errors.loc[DUPLICATE, "price"] == clean.loc[DUPLICATE, "price"]


def test_error_file_one_missing_row_in_autumn_double_hour():
    """With the first 02:15 missing, the second 02:15 (CET, 01:15 UTC) still
    gets its own UTC slot instead of taking the empty one."""
    clean, errors = clean_of(AUTUMN_FILE), clean_of(ERROR_FILE)
    second = pd.Timestamp("2025-10-26 01:15", tz="UTC")
    assert pd.isna(errors.loc[FIRST_AUTUMN_0215, "imbalance"])
    assert errors.loc[second, "imbalance"] == clean.loc[second, "imbalance"]


def test_error_file_missing_values_stay_missing_in_lags():
    """A missing value is never filled from a neighbour: every lag that points
    at it is NaN too."""
    features = build_features(clean_of(ERROR_FILE))
    checked = 0
    for lag in (96, *LAGS):
        column = features[f"imbalance_lag{lag}"]
        for source in MISSING_IMBALANCE:
            later = source + pd.Timedelta(minutes=15 * lag)
            if later in column.index:
                checked += 1
                assert pd.isna(column[later]), f"lag {lag} filled the gap at {source}"
    assert checked > 100, "slice too short: the lags point outside it"


def test_error_file_aggregates_skip_missing_values():
    """Day-D aggregates and the 7-day mean use the values that exist and ignore
    the missing ones. A day without any known value gives NaN instead of a
    value borrowed from another day."""
    clean, errors = clean_of(AUTUMN_FILE), clean_of(ERROR_FILE)
    features = build_features(errors)
    aggregates = ["issue_day_mean", "issue_day_max", "issue_day_last"]

    # 21.10 (UTC) misses 3 imbalance values before 22:45; the mean uses the other 89.
    day_d = pd.date_range("2025-10-21", periods=92, freq="15min", tz="UTC")
    present = [t for t in day_d if t not in MISSING_IMBALANCE]
    assert len(present) == 89
    assert features.loc[pd.Timestamp("2025-10-22 06:00", tz="UTC"), "issue_day_mean"] == pytest.approx(
        clean.loc[present, "imbalance"].mean()
    )

    # Local 23.10 starts at 22:00 UTC on 22.10, so 22:00 to 22:45 UTC are missing
    # and "last" falls back to the newest value that exists, 21:45 UTC.
    assert features.loc[pd.Timestamp("2025-10-23 12:00", tz="UTC"), "issue_day_last"] == (
        clean.loc[pd.Timestamp("2025-10-22 21:45", tz="UTC"), "imbalance"]
    )

    # Local 29.10 covers 00:00 to 22:45 UTC on 29.10: nothing is known on that D.
    day_after = pd.date_range("2025-10-30", periods=96, freq="15min", tz="UTC")
    assert features.loc[day_after, aggregates].isna().all().all()

    # Target 31.10 12:00 UTC: of D-1 .. D-7 (29.10 back to 23.10), 29.10 is missing.
    target = pd.Timestamp("2025-10-31 12:00", tz="UTC")
    days = [target - pd.Timedelta(days=k) for k in range(2, 9)]
    assert days[0] in MISSING_IMBALANCE
    assert features.loc[target, "imbalance_same_qh_mean7"] == pytest.approx(
        clean.loc[days[1:], "imbalance"].mean()
    )


def utc_rows(key, grid_utc, value, loaded_at=LOADED):
    """Fake 2026/daily-style rows: UTC label."""
    return [(key, loaded_at,
            {
                "Date Time [UTC]": t.strftime("%d.%m.%Y %H:%M"),
                "Total System Imbalance": str(value),
                "AE-Preis": "9.0",
            },)
        for t in grid_utc]


def test_yearly_wins_over_daily_and_newest_daily_wins():
    """Same timestamps from three sources: the corrected yearly file beats daily
    snapshots, and among daily snapshots the newest one wins."""
    grid = pd.date_range("2026-01-01", periods=10, freq="15min", tz="UTC")
    old, new = LOADED - pd.Timedelta(days=1), LOADED
    rows = (
        utc_rows("2026", grid, 1, LOADED)                 # corrected yearly
        + utc_rows("daily-2026-10-24", grid, 2, old)       # older snapshot
        + utc_rows("daily-2026-10-25", grid, 3, new)       # newer snapshot
    )

    assert (build_clean(rows)["imbalance"] == 1).all()

    daily_only = utc_rows("daily-2026-10-24", grid, 2, old) + utc_rows("daily-2026-10-25", grid, 3, new)
    assert (build_clean(daily_only)["imbalance"] == 3).all()


def test_2024_without_single_price_gives_nan_price():
    """The 2024 file has only long/short prices and no single price, so the
    price column must be NaN instead of raising an error."""
    grid = pd.date_range("2024-11-01", periods=4, freq="15min", tz="UTC")
    rows = [("2024", LOADED, {
            "Date Time": t,
            "Total System Imbalance (Positiv = long / Negativ = short)": "5",
            "AE-Preis long": "1", "AE-Preis short": "2",
        })
        for t in grid.tz_convert("Europe/Zurich").strftime("%d.%m.%Y %H:%M")]

    assert build_clean(rows)["price"].isna().all()


def test_lag_constants_respect_issue_time():
    """Every configured lag is at least MIN_LAG (100 steps), the distance from the
    last known value (22:45) to the last forecast step (23:45 on D+1)."""
    assert all(lag >= MIN_LAG for lag in LAGS)


# Issue-time guard (editorial MS2 A2). The spec is fixed here on purpose and not
# imported from transform.py: a later LAST_KNOWN_UTC there must fail this test.
DAY_D = pd.Timestamp("2026-01-15", tz="UTC")
LAST_KNOWN = DAY_D + pd.Timedelta(hours=22, minutes=45)
TARGETS = pd.date_range(DAY_D + pd.Timedelta(days=1), periods=96, freq="15min")
# Calendar columns derive from the target timestamp itself, not from a measured value.
CALENDAR_COLUMNS = {"quarter_of_day", "day_of_week", "month"}


def timestamp_clean() -> pd.DataFrame:
    """20 days of clean data where imbalance and price both hold the epoch
    seconds of their own quarter-hour, so every feature value tells which
    timestamp it was computed from."""
    grid = pd.date_range("2026-01-01", periods=96 * 20, freq="15min", tz="UTC")
    rows = [("2026", LOADED, {
                "Date Time [UTC]": t.strftime("%d.%m.%Y %H:%M"),
                "Total System Imbalance": str(int(t.timestamp())),
                "AE-Preis": str(int(t.timestamp())),
            })
            for t in grid]
    return build_clean(rows)


def measured_columns(features: pd.DataFrame) -> list[str]:
    """Every feature column built from measured values: all but target and calendar."""
    assert CALENDAR_COLUMNS <= set(features.columns), "calendar column renamed: update CALENDAR_COLUMNS"
    return [c for c in features.columns if c != "target" and c not in CALENDAR_COLUMNS]


def test_features_use_only_values_known_at_issue_time():
    """For all 96 steps of D+1, every measured feature comes from a source value
    at or before 22:45 UTC on D (the last value published before the 23:20 issue
    time). NaN counts as not used, so a lag masked for late steps passes."""
    features = build_features(timestamp_clean()).loc[TARGETS]
    assert len(features) == 96
    last_known = LAST_KNOWN.timestamp()

    for col in measured_columns(features):
        values = features[col]
        assert values.notna().any(), f"{col} is NaN for all of D+1: test would pass without throwing an error"
        late = values[values > last_known]
        assert late.empty, (
            f"{col} uses values after 22:45 on D, first at step "
            f"{late.index[0]:%H:%M} on D+1 (source {pd.Timestamp(late.iloc[0], unit='s'):%d.%m %H:%M})"
        )


def test_features_unchanged_when_values_after_issue_time_change():
    """Overwrite every value after 22:45 on D: no measured feature of D+1 may
    change. Catches leaks the timestamp check can miss, such as a mean whose
    window mixes old and future values."""
    clean = timestamp_clean()
    tampered = clean.copy()
    tampered.loc[tampered.index > LAST_KNOWN, ["imbalance", "price"]] = -0.0001

    original = build_features(clean).loc[TARGETS]
    columns = measured_columns(original)
    pd.testing.assert_frame_equal(
        original[columns], build_features(tampered).loc[TARGETS, columns]
    )


def test_feature_rows_reach_the_forecast_day():
    """Data that ends at 22:45 on D, as at issue time, still gives all 96 rows of
    D+1: no target, and the same features the complete data gives. The nightly
    forecast needs these rows before any value of D+1 exists."""
    full = timestamp_clean()
    features = build_features(full.loc[:LAST_KNOWN])
    assert features.index[-1] == TARGETS[-1]

    forecast_day = features.loc[TARGETS]
    assert len(forecast_day) == 96
    assert forecast_day["target"].isna().all()
    columns = list(FEATURE_COLUMNS)
    pd.testing.assert_frame_equal(forecast_day[columns], build_features(full).loc[TARGETS, columns])
