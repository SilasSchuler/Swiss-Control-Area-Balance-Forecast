"""Writes the test CSVs in this folder from the real Swissgrid 2025 yearly file.

    uv run python tests/data/make_test_files.py full-2025.csv   # slices + error file
    uv run python tests/data/make_test_files.py                 # error file only

The full year (4.6 MB) is no longer in the repo. Download
control-area-balance-2025.csv from Swissgrid, or take the copy from git:
    git show e14f652:tests/data/swissgrid-2025.csv > full-2025.csv

Edits run line by line, so header, delimiter, CRLF line endings and number
format stay those of the Swissgrid download. Timestamps are Zurich local time,
as in the file. README.md lists the same errors, and tests/test_transform.py
checks what the pipeline makes of each one.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
SPRING = HERE / "swissgrid-2025-spring.csv"
AUTUMN = HERE / "swissgrid-2025-autumn.csv"
AUTUMN_ERRORS = HERE / "swissgrid-2025-autumn-errors.csv"

# Two weeks around each DST change, Monday to Sunday.
SLICES = {SPRING: date(2025, 3, 24), AUTUMN: date(2025, 10, 20)}
SLICE_DAYS = 14

TS = "Date Time"
IMBALANCE = "Total System Imbalance (Positiv = long / Negativ = short)"
PRICE = "AE-Preis per 2026"

# (timestamp, column, new cell value)
CELL_EDITS = [
    ("21.10.2025 12:00", IMBALANCE, ""),       # empty cell
    ("21.10.2025 12:15", IMBALANCE, "n/a"),    # text instead of a number
    ("21.10.2025 12:30", PRICE, ""),           # price missing, imbalance present
    ("21.10.2025 12:45", IMBALANCE, ""),       # both missing
    ("21.10.2025 12:45", PRICE, ""),
    ("24.10.2025 06:00", TS, ""),              # row without a timestamp
]
DELETED_ROWS = [
    # First hour of 23.10 local = 22:00 to 22:45 UTC on 22.10, the end of the
    # day-D window, so issue_day_last has to fall back to an earlier value.
    *(f"23.10.2025 00:{m:02d}" for m in (0, 15, 30, 45)),
    *(f"29.10.2025 {h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)),  # whole day
]
# The first 02:15 of the autumn double hour. The second 02:15 stays, so the
# rows still tell the two passes apart.
DELETED_FIRST_OCCURRENCE = ["26.10.2025 02:15"]
# Appended right after the original row: same timestamp, different imbalance.
DUPLICATES = [("23.10.2025 10:00", "999")]


def read_lines(path: Path) -> tuple[str, list[str]]:
    lines = path.read_bytes().decode("utf-8").split("\r\n")
    if lines[-1] == "":
        lines = lines[:-1]
    return lines[0], lines[1:]


def write_lines(path: Path, header: str, rows: list[str]) -> None:
    path.write_bytes(("\r\n".join([header, *rows]) + "\r\n").encode("utf-8"))
    print(f"{path.name}: {len(rows)} rows")


def write_slices(full_year: Path) -> None:
    header, rows = read_lines(full_year)
    for path, start in SLICES.items():
        days = {(start + timedelta(days=i)).strftime("%d.%m.%Y") for i in range(SLICE_DAYS)}
        write_lines(path, header, [r for r in rows if r[:10] in days])


def write_errors() -> None:
    header, rows = read_lines(AUTUMN)
    columns = header.split(";")
    ts_i, imb_i = columns.index(TS), columns.index(IMBALANCE)

    out = []
    seen_first: set[str] = set()
    for line in rows:
        cells = line.split(";")
        ts = cells[ts_i]
        if ts in DELETED_ROWS:
            continue
        if ts in DELETED_FIRST_OCCURRENCE and ts not in seen_first:
            seen_first.add(ts)
            continue
        for when, column, value in CELL_EDITS:
            if ts == when:
                cells[columns.index(column)] = value
        out.append(";".join(cells))
        for when, value in DUPLICATES:
            if ts == when:
                dup = line.split(";")
                dup[imb_i] = value
                out.append(";".join(dup))
    write_lines(AUTUMN_ERRORS, header, out)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        write_slices(Path(sys.argv[1]))
    write_errors()
