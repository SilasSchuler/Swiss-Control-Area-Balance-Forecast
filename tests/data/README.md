# Test data

Two-week slices of the real Swissgrid yearly file for 2025 (Zurich local time), one around each
DST change, plus an error copy of the autumn slice.

| File | What it is | Used by |
|---|---|---|
| `swissgrid-2025-spring.csv` | 24.03. to 06.04.2025, unchanged. 30.03. has 92 quarter-hours. | grid and DST test |
| `swissgrid-2025-autumn.csv` | 20.10. to 02.11.2025, unchanged. 26.10. has 100 quarter-hours (02:00 to 02:45 twice). | grid and DST test, lag test, reference for the error file |
| `swissgrid-2025-autumn-errors.csv` | The autumn slice with the errors below injected. | grid and DST test, the `test_error_file_*` tests |
| `make_test_files.py` | Writes the three files. | run by hand after a change to the error list |

Regenerate:

```
# error file only, from the committed autumn slice
uv run python tests/data/make_test_files.py

# slices too, from the full year (no longer in the repo, 4.6 MB)
git show e14f652:tests/data/swissgrid-2025.csv > full-2025.csv
uv run python tests/data/make_test_files.py full-2025.csv
```

## Errors in `swissgrid-2025-autumn-errors.csv`

Times are Zurich local time, as in the file (UTC+2 until 26.10., UTC+1 after). The "Expected"
column is what `build_clean` and `build_features` must make of the error, checked in
`tests/test_transform.py`.

| Where | Error | Expected |
|---|---|---|
| 21.10. 12:00 | imbalance cell empty | imbalance NaN, price kept |
| 21.10. 12:15 | imbalance is `n/a` | imbalance NaN, price kept |
| 21.10. 12:30 | price cell empty | price NaN, imbalance kept |
| 21.10. 12:45 | imbalance and price empty | both NaN |
| 23.10. 00:00 to 00:45 | 4 rows deleted (22:00 to 22:45 UTC on 22.10.) | 4 NaN quarter-hours; `issue_day_last` for 23.10. falls back to 21:45 UTC |
| 23.10. 10:00 | row appears twice, the second copy has imbalance 999 | one row, the later copy wins (999) |
| 24.10. 06:00 | timestamp cell empty | row dropped, that quarter-hour NaN |
| 26.10. first 02:15 | one row of the autumn double hour deleted | NaN; the second 02:15 still resolves, the day has 100 quarter-hours |
| 29.10. whole day | 96 rows deleted | 96 NaN quarter-hours; day-D aggregates for 30.10. NaN; the 7-day mean skips the day |

The grid still has 1,348 quarter-hours, and every value not listed here equals the autumn slice.
No lag fills a missing value from a neighbouring row.

Not in the file on purpose: if all four rows of the first pass of the autumn double hour
(02:00 to 02:45) are missing from a local-time file, `ambiguous="infer"` cannot tell the passes
apart and `build_clean` raises `ValueError`. Only the 2024 and 2025 files use local time; the
2026 and daily files carry a UTC column.
