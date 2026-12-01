"""Content check for one Swissgrid download (editorial MS2 E3). Pure: no I/O.

A download is rejected when it has no rows, lacks the timestamp or imbalance
column, or has implausibly few rows next to the previous stored snapshot of
the same kind. The SHA-256 tells whether the bytes equal that snapshot.
"""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass

from .transform import IMBALANCE_COLUMNS, TS_COLUMNS

DELIMITER = ";"


class SnapshotRejected(Exception):
    """A download failed the content check and was not loaded."""


def parse_rows(raw_bytes: bytes) -> list[dict]:
    text = raw_bytes.decode("utf-8-sig")  # strips BOM if present
    return list(csv.DictReader(io.StringIO(text), delimiter=DELIMITER))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class SnapshotCheck:
    ok: bool
    rows: int
    sha256: str
    unchanged: bool  # same bytes as the previous stored snapshot of this kind
    reasons: tuple[str, ...]

    def summary(self) -> str:
        state = "unchanged" if self.unchanged else "new"
        notes = "; ".join(self.reasons) if self.reasons else "checks ok"
        return f"{self.rows} rows, {state}, sha256 {self.sha256[:12]}, {notes}"


class SnapshotCheckPolicy:
    # The daily file is a rolling ~24 h window (about 96 rows).
    # Half of the previous count still allows a short publication gap.
    MIN_DAILY_SHARE = 0.5

    def decide(self, kind: str, data: bytes, previous: bytes | None) -> SnapshotCheck:
        rows = parse_rows(data)
        digest = sha256(data)
        reasons: list[str] = []

        if not rows:
            reasons.append("zero rows")
        else:
            columns = rows[0].keys()
            if not any(c in columns for c in TS_COLUMNS):
                reasons.append(f"no timestamp column, got {sorted(columns)[:5]}")
            if not any(c in columns for c in IMBALANCE_COLUMNS):
                reasons.append("no imbalance column")

        unchanged = previous is not None and sha256(previous) == digest
        if previous is not None and rows and not unchanged:
            prev_rows = len(parse_rows(previous))
            if kind == "daily" and len(rows) < self.MIN_DAILY_SHARE * prev_rows:
                reasons.append(f"daily file has {len(rows)} rows, previous had {prev_rows}")
            # A yearly file only grows during its year; fewer rows means a broken file.
            if kind != "daily" and len(rows) < prev_rows:
                reasons.append(f"yearly file shrank from {prev_rows} to {len(rows)} rows")

        return SnapshotCheck(not reasons, len(rows), digest, unchanged, tuple(reasons))
