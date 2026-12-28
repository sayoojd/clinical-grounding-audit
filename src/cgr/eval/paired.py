"""Paired accuracy differences on identical examples, exact McNemar tests and bootstrap CIs (Section IV)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .stats import mcnemar_test

MEANINGFUL_EFFECT = 0.10


@dataclass
class PairedDelta:
    dataset: str
    system: str
    variant: str
    metric: str
    n_paired: int
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_canonical_only: int
    n_variant_only: int
    min_detectable: float

    @property
    def significant(self) -> bool:
        return bool(self.p_value < 0.05 and not (self.ci_low <= 0.0 <= self.ci_high))

    @property
    def widest_effect_admitted(self) -> float:
        return max(abs(self.ci_low), abs(self.ci_high))

    @property
    def verdict(self) -> str:
        if self.significant:
            return "DEPENDS" if self.delta > 0 else "INVERTED"
        if self.widest_effect_admitted < MEANINGFUL_EFFECT:
            return "NULL (bounded)"
        return "UNDERPOWERED"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["significant"] = self.significant
        d["verdict"] = self.verdict
        return d


def min_detectable_delta(n: int, discordant_frac: float = 0.25,
                         alpha_z: float = 1.96) -> float:
    if n <= 0:
        return float("inf")
    d = max(discordant_frac * n, 1.0)
    return float(alpha_z * np.sqrt(d) / n)


def pair_records(a_recs: Iterable[dict], b_recs: Iterable[dict], key: str
                 ) -> tuple[np.ndarray, np.ndarray]:
    A: dict[str, list[float]] = {}
    B: dict[str, list[float]] = {}
    for recs, into in ((a_recs, A), (b_recs, B)):
        for r in recs:
            v = r.get(key)
            if v is None or "example_id" not in r:
                continue
            into.setdefault(r["example_id"], []).append(float(v))
    ids = sorted(set(A) & set(B))
    return (np.array([float(np.mean(A[i])) for i in ids]),
            np.array([float(np.mean(B[i])) for i in ids]))


def _boot_ci(d: np.ndarray, n_boot: int = 10_000, seed: int = 0
             ) -> tuple[float, float, float]:
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def compare(a_recs: Sequence[dict], b_recs: Sequence[dict], *, dataset: str,
            system: str, variant: str, metric: str = "correct",
            seed: int = 0) -> PairedDelta | None:
    a, b = pair_records(a_recs, b_recs, metric)
    if a.size == 0:
        return None
    mean, lo, hi = _boot_ci(a - b, seed=seed)
    if metric == "correct":
        tr = mcnemar_test(a.round().astype(int), b.round().astype(int))
        p = tr.p_value
        n01 = int(((a.round() == 1) & (b.round() == 0)).sum())
        n10 = int(((a.round() == 0) & (b.round() == 1)).sum())
    else:
        from .stats import wilcoxon_test
        p = wilcoxon_test(a, b).p_value
        n01 = n10 = -1
    return PairedDelta(dataset=dataset, system=system, variant=variant,
                       metric=metric, n_paired=int(a.size), delta=mean,
                       ci_low=lo, ci_high=hi, p_value=p,
                       n_canonical_only=n01, n_variant_only=n10,
                       min_detectable=min_detectable_delta(int(a.size)))
