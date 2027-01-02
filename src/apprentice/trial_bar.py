"""An exact binomial test for repeated tries on the same held-out pairs."""

from typing import NamedTuple

_PACT_KEY = "PACT:trial_bar"


class TrialResult(NamedTuple):
    """The exact decision and the two probabilities reported as floats."""

    passed: bool
    chance: float
    allowed: float


def _binomial_tail_ratio(right: int, total: int, mark: float) -> tuple[int, int]:
    """Return the exact numerator and denominator of P(X >= right)."""
    if right == 0 or mark == 1:
        return 1, 1
    if mark == 0:
        return 0, 1

    # Count outcomes with at most total - right misses. If there are fewer
    # terms below right, count those instead and subtract using exact integers.
    hit, scale = mark.as_integer_ratio()
    miss = scale - hit
    limit = total - right
    complement = right <= limit
    if complement:
        hit, miss = miss, hit
        limit = right - 1

    # Horner's rule in hit, with coefficients C(total, i) * miss**i.
    coefficient = numerator = 1
    for i in range(1, limit + 1):
        coefficient = coefficient * (total - i + 1) * miss // i
        numerator = numerator * hit + coefficient
    numerator *= hit ** (total - limit)
    denominator = scale**total
    if complement:
        numerator = denominator - numerator
    return numerator, denominator


def clears(
    right: int, total: int, mark: float, tried_before: int, risk: float = 0.05
) -> TrialResult:
    """Return (passed, chance, allowed) for `right` successes out of `total`.

    The chance of at least `right` successes at the mark must be at most
    this try's allowance. For k = tried_before + 1 the allowance is
    risk * (1/k - 1/(k+1)), so all tries together spend at most `risk`.
    """
    for name, count in (("right", right), ("total", total), ("tried_before", tried_before)):
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if right > total:
        raise ValueError("right cannot exceed total")
    if not 0 <= mark <= 1:
        raise ValueError("mark must be in [0, 1]")
    if not 0 <= risk <= 1:
        raise ValueError("risk must be in [0, 1]")

    k = tried_before + 1
    allowed_num, allowed_den = risk.as_integer_ratio()
    allowed_den *= k * (k + 1)
    chance_num, chance_den = _binomial_tail_ratio(right, total, mark)
    # Compare the fractions before converting even very small tails to floats.
    passed = chance_num * allowed_den <= allowed_num * chance_den
    return TrialResult(passed, chance_num / chance_den, allowed_num / allowed_den)
