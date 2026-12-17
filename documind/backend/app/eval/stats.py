"""
Statistics for evaluation. Standard library only, and NO imports from `app`, so the
RAGAS-only venv (score.py) can use it too.

Why this exists: a metric on a small question set is an estimate, not a fact. Every
number the harness prints carries an interval, and every before/after claim is a
PAIRED comparison (same questions under both configurations), because paired
differences are far less noisy than comparing two independent averages.

Caveat that applies to everything here: questions drawn from the same document are
correlated, so the intervals are somewhat optimistic. Treat them as a floor on the
real uncertainty.
"""
import math
import random
from typing import Callable, Optional, Sequence

Z95 = 1.959964
Z80_POWER = 0.841621  # one-sided z for 80% power


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion. Behaves sensibly at 0/n and n/n, unlike the normal approximation."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for `stat` (default: the mean). Deterministic for a fixed seed."""
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return (float("nan"), float("nan"))
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def summarize(values: Sequence[float], seed: int = 0) -> dict:
    """{'n', 'mean', 'ci_low', 'ci_high'} for one metric, ignoring missing values."""
    clean = [v for v in values if v is not None and not math.isnan(v)]
    lo, hi = bootstrap_ci(clean, seed=seed)
    return {"n": len(clean), "mean": mean(clean), "ci_low": lo, "ci_high": hi}


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 5000, alpha: float = 0.05, seed: int = 0
) -> dict:
    """
    Paired comparison of the same questions under configuration A and B (b - a).
    Returns the mean difference, its bootstrap CI, and a two-sided bootstrap p-value
    for 'no difference'. a[i] and b[i] must be the same question.
    """
    if len(a) != len(b):
        raise ValueError(f"paired samples must have equal length ({len(a)} vs {len(b)})")
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and not (math.isnan(x) or math.isnan(y))]
    if not pairs:
        return {"n": 0, "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p": float("nan")}
    diffs = [y - x for x, y in pairs]
    n = len(diffs)
    rng = random.Random(seed)
    boots = sorted(mean([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    le0 = sum(1 for d in boots if d <= 0) / n_boot
    ge0 = sum(1 for d in boots if d >= 0) / n_boot
    return {"n": n, "diff": mean(diffs), "ci_low": lo, "ci_high": hi, "p": min(1.0, 2 * min(le0, ge0))}


def min_detectable_diff(n: int, sd_of_diffs: float, power_z: float = Z80_POWER, z: float = Z95) -> float:
    """Smallest true paired difference detectable with ~80% power at alpha 0.05 for n questions."""
    return (z + power_z) * sd_of_diffs / math.sqrt(n) if n > 0 else float("inf")


def required_n(delta: float, sd_of_diffs: float, power_z: float = Z80_POWER, z: float = Z95) -> int:
    """Questions needed to detect a paired difference of `delta` with ~80% power."""
    return math.ceil(((z + power_z) * sd_of_diffs / delta) ** 2) if delta > 0 else 10**9


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Chance-corrected agreement between two labelings (e.g. LLM judge vs human)."""
    if len(a) != len(b) or not a:
        raise ValueError("labelings must be non-empty and equal length")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = set(a) | set(b)
    expected = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in cats)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # average rank for ties
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Rank correlation, used for bias checks such as 'does the judge score longer answers higher?'."""
    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def fmt_ci(summary: dict, digits: int = 3) -> str:
    """'0.812 [0.700, 0.900] n=35'."""
    if not summary or summary.get("n", 0) == 0:
        return "n/a"
    return f"{summary['mean']:.{digits}f} [{summary['ci_low']:.{digits}f}, {summary['ci_high']:.{digits}f}] n={summary['n']}"
