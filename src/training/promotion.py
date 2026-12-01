"""Champion rule (decided 30.11.2026, MS3).

The first run becomes champion. A later model replaces it only if, on the same
rows, its MAE is below the champion's and its skill against the zero forecast is
at least `skill_min`. The 1 % default is a value to observe; the final threshold
is decided in MS4. The rule keeps a weaker model out; it does not act when the
champion itself falls behind the zero forecast (open for MS4).
"""

from __future__ import annotations

from dataclasses import dataclass

from .evaluation import Score

SKILL_MIN = 0.01


class ScoresNotComparable(ValueError):
    """Candidate and champion were scored on different rows."""


@dataclass(frozen=True)
class PromotionDecision:
    """Whether a candidate becomes champion, and why."""

    promote: bool
    reason: str


@dataclass(frozen=True)
class PromotionPolicy:
    """The champion rule: lower MAE and a minimum skill on the same rows."""

    skill_min: float = SKILL_MIN

    def decide(self, candidate: Score, champion: Score | None) -> PromotionDecision:
        """Decide whether the candidate replaces the champion."""
        if champion is None:
            return PromotionDecision(True, "first run: no champion yet")
        if candidate.rows != champion.rows or abs(candidate.zero_mae - champion.zero_mae) > 1e-9:
            raise ScoresNotComparable(
                f"candidate scored on {candidate.rows} rows (zero MAE {candidate.zero_mae:.3f}), "
                f"champion on {champion.rows} (zero MAE {champion.zero_mae:.3f}): the rule needs the same rows"
            )
        if candidate.mae >= champion.mae:
            return PromotionDecision(False, f"MAE {candidate.mae:.2f} MW not below the champion's {champion.mae:.2f} MW")
        if candidate.skill < self.skill_min:
            return PromotionDecision(False, f"skill {candidate.skill:+.1%} below the required {self.skill_min:.0%}")
        return PromotionDecision(True, f"MAE {candidate.mae:.2f} below {champion.mae:.2f} MW, skill {candidate.skill:+.1%}")
